#include "duckdb/function/scalar_function_input.hpp"
#include "catch.hpp"
#include "test_helpers.hpp"

#include "duckdb/common/array.hpp"
#include "duckdb/common/file_system.hpp"
#include "duckdb/common/limits.hpp"
#include "duckdb/common/shared_ptr.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "duckdb/common/vector/vector_writer.hpp"
#include "duckdb/execution/join_hashtable.hpp"
#include "duckdb/execution/operator/aggregate/ungrouped_aggregate_state.hpp"
#include "duckdb/execution/operator/join/join_filter_pushdown.hpp"
#include "duckdb/execution/operator/join/physical_hash_join.hpp"
#include "duckdb/execution/operator/scan/physical_dummy_scan.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/filter/table_filter_functions.hpp"
#include "duckdb/storage/buffer/block_handle.hpp"
#include "duckdb/storage/buffer/buffer_handle.hpp"
#include "duckdb/storage/buffer/buffer_pool.hpp"
#include "duckdb/storage/buffer/buffer_pool_reservation.hpp"
#include "duckdb/storage/buffer_manager.hpp"
#include "duckdb/storage/statistics/base_statistics.hpp"
#include "duckdb/storage/statistics/numeric_stats.hpp"

#include <functional>
#include <future>

using namespace duckdb;

TEST_CASE("Perfect hash scan filters retain the numeric membership words", "[filter][prefix_range]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto words = make_shared_ptr<HugeAllocation>(BufferAllocator::Get(*con.context).AllocateHuge(2 * sizeof(uint64_t)));
	auto data = reinterpret_cast<uint64_t *>(words->get());
	data[0] = ~uint64_t(0);
	// 65 numeric keys followed by the separate NULL slot.
	data[1] = 3;
	weak_ptr<HugeAllocation> owner = words;
	auto filter = PrefixRangeFilter::FromMembershipBitmap(Value::INTEGER(-64), 65, std::move(words));
	REQUIRE_FALSE(owner.expired());
	REQUIRE(filter->IsExact());
	REQUIRE(filter->GetOwnedBitmapSize() == 0);
	REQUIRE_FALSE(filter->Compress(*con.context).folded);
	REQUIRE(filter->LookupRange(Value::INTEGER(-64), Value::INTEGER(0)) == FilterPropagateResult::FILTER_ALWAYS_TRUE);
	REQUIRE(filter->LookupRange(Value::INTEGER(1), Value::INTEGER(1)) == FilterPropagateResult::FILTER_ALWAYS_FALSE);
	filter.reset();
	REQUIRE(owner.expired());
}

static bool PrefixRangeContains(const PrefixRangeFilter &filter, const Value &key) {
	Vector probe(key, count_t(1));
	SelectionVector selection(1);
	return filter.LookupKeys(probe, selection, 1) == 1;
}

TEST_CASE("Prefix range bitmap folding preserves aligned runs across word boundaries", "[filter][prefix_range]") {
	const idx_t domain = GENERATE(63, 64, 65, 127, 128, 129, 193, 257);
	DuckDB db(nullptr);
	Connection con(db);
	auto &context = *con.context;
	constexpr int64_t MIN_KEY = -70;
	auto filter = PrefixRangeFilter::CreatePrefixRangeFilter(LogicalType::BIGINT);
	filter->Initialize(context, domain, Value::BIGINT(MIN_KEY), Value::BIGINT(MIN_KEY + int64_t(domain) - 1), domain);

	vector<bool> occupied(domain);
	for (idx_t lane = 0; lane < 2; lane++) {
		Vector keys(LogicalType::BIGINT, domain);
		{
			auto writer = FlatVector::Writer<int64_t>(keys, domain);
			for (idx_t i = 0; i < domain; i++) {
				occupied[i] = (i / 4) % 3 != 1;
				if (occupied[i] && i % 2 == lane) {
					writer.WriteValue(MIN_KEY + int64_t(i));
				} else {
					writer.WriteNull();
				}
			}
		}
		auto build = filter->InitializeBuildState(context);
		filter->InsertKeys(keys, *build);
		filter->MergeBuildState(std::move(build));
	}

	const auto original_size = filter->GetOwnedBitmapSize();
	const auto compression = filter->Compress(context);
	REQUIRE(compression.folded == (domain > 64));
	REQUIRE(filter->GetOwnedBitmapSize() == original_size - compression.released);
	REQUIRE(filter->IsExact());
	REQUIRE_FALSE(PrefixRangeContains(*filter, Value(LogicalType::BIGINT)));
	REQUIRE_FALSE(PrefixRangeContains(*filter, Value::BIGINT(MIN_KEY - 1)));
	REQUIRE_FALSE(PrefixRangeContains(*filter, Value::BIGINT(MIN_KEY + int64_t(domain))));
	for (idx_t lower = 0; lower < domain; lower++) {
		const auto min = Value::BIGINT(MIN_KEY + int64_t(lower));
		REQUIRE(PrefixRangeContains(*filter, min) == occupied[lower]);
		bool matches = false;
		for (idx_t upper = lower; upper < domain; upper++) {
			matches |= occupied[upper];
			const auto max = Value::BIGINT(MIN_KEY + int64_t(upper));
			const auto result = filter->LookupRange(min, max);
			REQUIRE((result != FilterPropagateResult::FILTER_ALWAYS_FALSE) == matches);
		}
	}
}

static constexpr int64_t LOSSY_FOLD_DOMAIN_SIZE = 1048576;

static unique_ptr<PrefixRangeFilter> CreateLossyFoldFixture(ClientContext &context,
                                                            int64_t domain_size = LOSSY_FOLD_DOMAIN_SIZE) {
	auto filter = PrefixRangeFilter::CreatePrefixRangeFilter(LogicalType::BIGINT);
	filter->Initialize(context, 512, Value::BIGINT(0), Value::BIGINT(domain_size - 1), domain_size);
	Vector keys(LogicalType::BIGINT, 512);
	{
		auto writer = FlatVector::Writer<int64_t>(keys, 512);
		for (int64_t key = 0; key < 256; key++) {
			writer.WriteValue(key == 1 ? 0 : key);
		}
		for (int64_t key = domain_size - 256; key < domain_size; key++) {
			writer.WriteValue(key);
		}
	}
	auto build = filter->InitializeBuildState(context, true);
	filter->InsertKeys(keys, *build);
	filter->MergeBuildState(std::move(build));
	return filter;
}

TEST_CASE("Shrinkable backing charges whole pages within the heap allocation", "[filter][prefix_range]") {
	DuckDB db(nullptr);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("SET enable_block_allocator=true;"));
	auto &manager = BufferManager::GetBufferManager(*con.context);
	auto &allocator = manager.GetBufferAllocator();
	const auto baseline = manager.GetUsedMemory();
	constexpr idx_t ALIGNED_SIZE = 1ULL << 20;
	constexpr idx_t RETAINED_SIZE = ALIGNED_SIZE / 2;
	constexpr idx_t ALIGNMENT_SLACK = 64;

	SECTION("The charged size rounds the payload, and shrinking returns only whole pages") {
		constexpr idx_t PAYLOAD_SIZE = ALIGNED_SIZE - sizeof(uint64_t);
		auto buffer = allocator.AllocateShrinkable(PAYLOAD_SIZE, PAYLOAD_SIZE + ALIGNMENT_SLACK);
		const auto allocated = buffer.GetSize();
		REQUIRE(manager.GetUsedMemory() == baseline + allocated);
		buffer.get()[0] = 15;
		buffer.ReleaseTail(RETAINED_SIZE - sizeof(uint64_t));
#if INTPTR_MAX == INT64_MAX && (defined(__linux__) || defined(__APPLE__))
		REQUIRE(allocated == ALIGNED_SIZE);
		REQUIRE(buffer.GetSize() == RETAINED_SIZE);
#endif
		REQUIRE(buffer.get()[0] == 15);
		REQUIRE(manager.GetUsedMemory() == baseline + buffer.GetSize());
		buffer.Reset();
		REQUIRE(manager.GetUsedMemory() == baseline);
	}
	SECTION("A payload crossing a page boundary uses the heap when the mapping costs more") {
		constexpr idx_t PAYLOAD_SIZE = ALIGNED_SIZE + sizeof(uint64_t);
		constexpr idx_t HEAP_SIZE = PAYLOAD_SIZE + ALIGNMENT_SLACK;
		manager.SetMemoryLimit(baseline + HEAP_SIZE);
		auto buffer = allocator.AllocateShrinkable(PAYLOAD_SIZE, HEAP_SIZE);
		REQUIRE(buffer.GetSize() == HEAP_SIZE);
		buffer.ReleaseTail(RETAINED_SIZE);
		REQUIRE(buffer.GetSize() == HEAP_SIZE);
		REQUIRE(manager.GetUsedMemory() == baseline + HEAP_SIZE);
		buffer.Reset();
		REQUIRE(manager.GetUsedMemory() == baseline);
	}
}

#if INTPTR_MAX == INT64_MAX && (defined(__linux__) || defined(__APPLE__))
TEST_CASE("Only retained prefix range scan bitmaps use shrinkable backing", "[filter][prefix_range]") {
	const bool disable_compression = GENERATE(false, true);
	DuckDB db;
	Connection con(db);
	auto &context = *con.context;
	REQUIRE_NO_FAIL(con.Query("SET enable_block_allocator=true;"));
	if (disable_compression) {
		REQUIRE_NO_FAIL(con.Query("SET debug_disable_prefix_range_filter_compression=true;"));
	}
	PhysicalPlan plan(Allocator::Get(context));
	auto &op = plan.Make<PhysicalDummyScan>(vector<LogicalType> {LogicalType::BIGINT}, 0);
	vector<JoinCondition> conditions;
	for (idx_t key_idx = 0; key_idx < 2; key_idx++) {
		conditions.emplace_back(make_uniq<BoundReferenceExpression>(LogicalType::BIGINT, key_idx),
		                        make_uniq<BoundReferenceExpression>(LogicalType::BIGINT, key_idx),
		                        ExpressionType::COMPARE_EQUAL);
	}
	const vector<idx_t> output_columns;
	JoinHashTable ht(context, op, conditions, {}, JoinType::INNER, 0, output_columns, nullptr);
	auto layout = make_shared_ptr<TupleDataLayout>();
	layout->Initialize({LogicalType::BIGINT, LogicalType::BIGINT, LogicalType::HASH},
	                   TupleDataValidityType::CAN_HAVE_NULL_VALUES);
	ht.FinishInitWithLayout(layout);
	DataChunk build_row;
	build_row.Initialize(Allocator::Get(context), layout->GetTypes());
	FlatVector::Writer<int64_t>(build_row.data[0], 1).WriteValue(0);
	FlatVector::Writer<int64_t>(build_row.data[1], 1).WriteValue(0);
	FlatVector::Writer<hash_t>(build_row.data[2], 1).WriteValue(0);
	build_row.CheckCardinality(1);
	ht.GetDataCollection().Append(build_row);
	constexpr idx_t DOMAIN_SIZE = 1ULL << 20;
	const auto min = Value::BIGINT(0);
	const auto max = Value::BIGINT(DOMAIN_SIZE - 1);
	for (idx_t key_idx = 0; key_idx < 2; key_idx++) {
		ht.InitializePrefixRangeFilter(key_idx, min, max, DOMAIN_SIZE);
	}
	JoinFilterGlobalState scan_filters;
	scan_filters.deferred_column_filters.push_back(
	    {nullptr, DeferredRuntimeFilterType::PREFIX_RANGE, {}, ProjectionIndex(0), 1});
	auto &manager = BufferManager::GetBufferManager(context);
	const auto baseline = manager.GetUsedMemory();
	const auto heap_size = PrefixRangeFilter::ExactBitmapSize(DOMAIN_SIZE - 1);
	const auto retained_scan_size = disable_compression ? heap_size : DOMAIN_SIZE / 8;
	REQUIRE(ht.GetPrefixRangeBuildStateSize() == 2 * heap_size);

	auto retained_lane = ht.InitializePrefixRangeBuildState(scan_filters);
	REQUIRE(manager.GetUsedMemory() == baseline + heap_size + retained_scan_size);
	auto merge_lane = ht.InitializePrefixRangeBuildState(nullptr);
	REQUIRE(manager.GetUsedMemory() == baseline + 3 * heap_size + retained_scan_size);

	ht.MergePrefixRangeBuildState(retained_lane);
	ht.MergePrefixRangeBuildState(merge_lane);
	REQUIRE(ht.GetPrefixRangeFilter(0)->GetOwnedBitmapSize() == heap_size);
	REQUIRE(ht.GetPrefixRangeFilter(1)->GetOwnedBitmapSize() == retained_scan_size);
	REQUIRE(manager.GetUsedMemory() == baseline + heap_size + retained_scan_size);
}
#endif

TEST_CASE("Prefix range bitmap folding avoids spill and keeps the last accepted lossy level",
          "[filter][prefix_range]") {
	DuckDB db(nullptr);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("SET enable_block_allocator=true;"));
	auto &context = *con.context;
	auto filter = CreateLossyFoldFixture(context);
	const auto original_size = filter->GetOwnedBitmapSize();

	auto &manager = BufferManager::GetBufferManager(context);
	const auto spill_marker = TestCreatePath("prefix_range_spill_marker");
	{
		auto file = TestLocalFileSystem().OpenFile(spill_marker,
		                                           FileFlags::FILE_FLAGS_WRITE | FileFlags::FILE_FLAGS_FILE_CREATE_NEW);
	}
	manager.SetTemporaryDirectory(TestJoinPath(spill_marker, "spill"));
	// This unpinned block must be spilled if the allocator tries to evict it.
	auto pinned = manager.Allocate(MemoryTag::IN_MEMORY_TABLE, manager.GetBlockSize(), false);
	auto spill_block = pinned.GetBlockHandle();
	pinned.Destroy();

	const auto previous_limit = manager.GetMaxMemory();
	manager.SetMemoryLimit(manager.GetUsedMemory());
	const auto used = manager.GetUsedMemory();
	const auto compression = filter->Compress(context);
	REQUIRE(compression.folded);
	REQUIRE(manager.GetUsedMemory() == used - compression.released);
	REQUIRE_FALSE(spill_block->GetMemory().IsUnloaded());
	manager.SetMemoryLimit(previous_limit);
	REQUIRE(filter->GetOwnedBitmapSize() == original_size - compression.released);
#if INTPTR_MAX == INT64_MAX && (defined(__linux__) || defined(__APPLE__))
	REQUIRE(filter->GetOwnedBitmapSize() <= original_size / 2);
#endif
	REQUIRE_FALSE(filter->IsExact());
	REQUIRE(PrefixRangeContains(*filter, Value::BIGINT(1)));
	REQUIRE(PrefixRangeContains(*filter, Value::BIGINT(255)));
	REQUIRE_FALSE(PrefixRangeContains(*filter, Value::BIGINT(256)));
	REQUIRE_FALSE(PrefixRangeContains(*filter, Value::BIGINT(LOSSY_FOLD_DOMAIN_SIZE - 258)));
	REQUIRE(PrefixRangeContains(*filter, Value::BIGINT(LOSSY_FOLD_DOMAIN_SIZE - 1)));
	REQUIRE_FALSE(PrefixRangeContains(*filter, Value::BIGINT(LOSSY_FOLD_DOMAIN_SIZE)));
}

TEST_CASE("Prefix range bitmap folding preserves buffered memory charges under pressure", "[filter][prefix_range]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto &context = *con.context;
	REQUIRE_NO_FAIL(con.Query("SET threads=1; SET async_threads=0; SET temp_directory='';"));
	auto filter = CreateLossyFoldFixture(context);
	auto &manager = BufferManager::GetBufferManager(context);
	constexpr idx_t LIMIT = 64ULL << 20;
	constexpr idx_t REQUIRED_SIZE = 8ULL << 10;
	manager.SetMemoryLimit(LIMIT);
	auto &pool = manager.GetBufferPool();
	TempBufferPoolReservation pressure(MemoryTag::EXTENSION, pool, LIMIT - pool.GetUsedMemory() - REQUIRED_SIZE);
	const auto visible = pool.GetUsedMemory();
	// This charge is deliberately visible only to a flushing read of the per-CPU counters.
	TempBufferPoolReservation cached(MemoryTag::EXTENSION, pool, 2 * REQUIRED_SIZE);
	REQUIRE(pool.GetUsedMemory(false) == visible);

	const auto compression = filter->Compress(context);
	REQUIRE(pool.GetUsedMemory(false) == visible - compression.released);
	REQUIRE(compression.folded);
	REQUIRE_NOTHROW(manager.GetBufferAllocator().Allocate(REQUIRED_SIZE));
}

struct PrefixRangeAllocationHook : PrivateAllocatorData {
	idx_t bitmap_size = 0;
	std::function<void()> on_bitmap;

	static data_ptr_t Allocate(PrivateAllocatorData *data, idx_t size) {
		auto &hook = data->Cast<PrefixRangeAllocationHook>();
		if (size == hook.bitmap_size && hook.on_bitmap) {
			auto callback = std::move(hook.on_bitmap);
			callback();
		}
		return Allocator::DefaultAllocate(data, size);
	}
};

TEST_CASE("Prefix range heap fallback leaves room for concurrent required blocks", "[filter][prefix_range]") {
	DBConfig config;
	auto hook_state = make_uniq<PrefixRangeAllocationHook>();
	auto &hook = *hook_state;
	config.allocator = make_uniq<Allocator>(PrefixRangeAllocationHook::Allocate, Allocator::DefaultFree,
	                                        Allocator::DefaultReallocate, std::move(hook_state));
	DuckDB db(nullptr, &config);
	Connection con(db);
	Connection other(db);
	REQUIRE_NO_FAIL(con.Query("SET threads=1; SET async_threads=0; SET temp_directory='';"));
	auto &manager = BufferManager::GetBufferManager(*con.context);
	const auto previous_limit = manager.GetMaxMemory();
	constexpr auto DOMAIN_SIZE = LOSSY_FOLD_DOMAIN_SIZE + 1;
	const auto heap_size = PrefixRangeFilter::ExactBitmapSize(DOMAIN_SIZE - 1);
	constexpr idx_t REQUIRED_BLOCKS = 5;
	const auto required_size = REQUIRED_BLOCKS * manager.GetBlockAllocSize();
	manager.SetMemoryLimit(manager.GetUsedMemory() + heap_size + required_size);

	std::future<void> required_blocks;
	auto allocate_required_blocks = [&] {
		required_blocks = std::async(std::launch::async, [&] {
			auto &other_manager = BufferManager::GetBufferManager(*other.context);
			vector<BufferHandle> pinned_blocks;
			for (idx_t i = 0; i < REQUIRED_BLOCKS; i++) {
				pinned_blocks.push_back(
				    other_manager.Allocate(MemoryTag::IN_MEMORY_TABLE, other_manager.GetBlockSize(), false));
			}
		});
		required_blocks.wait();
	};
	// Pause the build after the pool has charged the required bitmap, and allocate the rest from another connection.
	hook.bitmap_size = heap_size;
	hook.on_bitmap = allocate_required_blocks;
	auto filter = CreateLossyFoldFixture(*con.context, DOMAIN_SIZE);
	hook.on_bitmap = nullptr;
	REQUIRE(required_blocks.valid());
	REQUIRE_NOTHROW(required_blocks.get());
	const auto compression = filter->Compress(*con.context);
	REQUIRE(compression.folded);
	REQUIRE(compression.released == 0);
	REQUIRE(filter->GetOwnedBitmapSize() == heap_size);
	manager.SetMemoryLimit(previous_limit);
}

TEST_CASE("Prefix range preflight bounds complete pairs and clips the tail", "[filter][prefix_range]") {
	const int64_t width = GENERATE(1, 2);
	const bool accepted = GENERATE(false, true);
	DuckDB db(nullptr);
	Connection con(db);
	auto &context = *con.context;
	constexpr int64_t LAST_BUCKET = 1 << 20;
	const auto max = LAST_BUCKET * width;
	auto filter = PrefixRangeFilter::CreatePrefixRangeFilter(LogicalType::BIGINT);
	filter->Initialize(context, 33, Value::BIGINT(0), Value::BIGINT(max), LAST_BUCKET + 1);
	Vector build_keys(LogicalType::BIGINT, 33);
	{
		auto writer = FlatVector::Writer<int64_t>(build_keys, 33);
		for (int64_t key = 0; key < 31; key++) {
			writer.WriteValue((!accepted && key == 1 ? 64 : key) * width);
		}
		writer.WriteValue(100 * width);
		writer.WriteValue(max);
	}
	auto build = filter->InitializeBuildState(context);
	filter->InsertKeys(build_keys, *build);
	filter->MergeBuildState(std::move(build));
	const auto original_size = filter->GetOwnedBitmapSize();
	const auto compression = filter->Compress(context);
	REQUIRE(compression.folded == accepted);
	REQUIRE(filter->GetOwnedBitmapSize() == original_size - compression.released);

	constexpr idx_t PROBE_COUNT = 8;
	Vector probes(LogicalType::BIGINT, PROBE_COUNT);
	{
		auto writer = FlatVector::Writer<int64_t>(probes, PROBE_COUNT);
		writer.WriteValue(31 * width);
		writer.WriteValue(0);
		writer.WriteValue(101 * width);
		writer.WriteValue(-1);
		writer.WriteValue(100 * width);
		writer.WriteValue(max);
		writer.WriteValue(max + 1);
		writer.WriteNull();
	}
	SelectionVector matches(PROBE_COUNT);
	const vector<idx_t> expected = accepted ? vector<idx_t> {0, 1, 2, 4, 5} : vector<idx_t> {1, 4, 5};
	REQUIRE(filter->LookupKeys(probes, matches, PROBE_COUNT) == expected.size());
	for (idx_t i = 0; i < expected.size(); i++) {
		REQUIRE(matches.get_index(i) == expected[i]);
	}
	SelectionVector reverse(PROBE_COUNT);
	for (idx_t i = 0; i < PROBE_COUNT; i++) {
		reverse.set_index(i, PROBE_COUNT - 1 - i);
	}
	REQUIRE(filter->LookupKeys(probes, reverse, matches, PROBE_COUNT) == expected.size());
	for (idx_t i = 0; i < expected.size(); i++) {
		REQUIRE(reverse.get_index(matches.get_index(i)) == expected[expected.size() - 1 - i]);
	}
}

TEST_CASE("Prefix range bitmap folding handles an initially shifted unsigned domain", "[filter][prefix_range]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto &context = *con.context;
	constexpr auto maximum = NumericLimits<uint64_t>::Maximum();
	constexpr uint64_t WIDTH = 1ULL << 51;
	auto filter = PrefixRangeFilter::CreatePrefixRangeFilter(LogicalType::UBIGINT);
	filter->Initialize(context, 4, Value::UBIGINT(0), Value::UBIGINT(maximum), 8192);
	Vector keys(LogicalType::UBIGINT, 4);
	{
		auto writer = FlatVector::Writer<uint64_t>(keys, 4);
		writer.WriteValue(0);
		writer.WriteValue(WIDTH);
		writer.WriteValue(maximum - WIDTH);
		writer.WriteValue(maximum);
	}
	auto build = filter->InitializeBuildState(context);
	filter->InsertKeys(keys, *build);
	filter->MergeBuildState(std::move(build));
	REQUIRE(filter->Compress(context).folded);
	REQUIRE_FALSE(filter->IsExact());
	REQUIRE(PrefixRangeContains(*filter, Value::UBIGINT(WIDTH + 1)));
	REQUIRE_FALSE(PrefixRangeContains(*filter, Value::UBIGINT(2 * WIDTH)));
	REQUIRE(PrefixRangeContains(*filter, Value::UBIGINT(maximum)));
}

TEST_CASE("Prefix range bitmap folding retains string prefix semantics", "[filter][prefix_range]") {
	if (!PrefixRangeFilter::SupportedType(LogicalType::VARCHAR)) {
		return;
	}
	DuckDB db(nullptr);
	Connection con(db);
	auto &context = *con.context;
	auto filter = PrefixRangeFilter::CreatePrefixRangeFilter(LogicalType::VARCHAR);
	filter->Initialize(context, 4, Value("aaa!"), Value("aaaz"), 128);
	Vector keys(LogicalType::VARCHAR, 4);
	{
		auto writer = FlatVector::Writer<string_t>(keys, 4);
		writer.WriteValue(string_t("aaa!"));
		writer.WriteValue(string_t("aaa\""));
		writer.WriteValue(string_t("aaay"));
		writer.WriteValue(string_t("aaaz"));
	}
	auto build = filter->InitializeBuildState(context);
	filter->InsertKeys(keys, *build);
	filter->MergeBuildState(std::move(build));
	REQUIRE(filter->Compress(context).folded);
	REQUIRE_FALSE(filter->IsExact());
	REQUIRE(PrefixRangeContains(*filter, Value("aaa!-suffix")));
	REQUIRE_FALSE(PrefixRangeContains(*filter, Value("aaax")));
}

TEST_CASE("Prefix range membership collisions follow the configured representation", "[filter][prefix_range]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto &context = *con.context;
	constexpr idx_t MAX_BITS = 64;

	SECTION("Numeric span below the budget is exact") {
		auto filter = PrefixRangeFilter::CreatePrefixRangeFilter(LogicalType::BIGINT);
		filter->Initialize(context, 2, Value::BIGINT(0), Value::BIGINT(MAX_BITS - 1), MAX_BITS);
		REQUIRE_FALSE(filter->IsInitialized());

		Vector keys(LogicalType::BIGINT, 2);
		{
			auto writer = FlatVector::Writer<int64_t>(keys, 2);
			writer.WriteValue(0);
			writer.WriteValue(MAX_BITS - 1);
		}
		auto state = filter->InitializeBuildState(context);
		filter->InsertKeys(keys, *state);
		filter->MergeBuildState(std::move(state));
		Vector probe(Value::BIGINT(1), count_t(1));
		SelectionVector selection(1);
		REQUIRE(filter->LookupKeys(probe, selection, 1) == 0);
	}

	SECTION("An exact bitmap covers the full UINTEGER domain") {
		constexpr idx_t bit_count = 1ULL << 32;
		auto filter = PrefixRangeFilter::CreatePrefixRangeFilter(LogicalType::UINTEGER);
		filter->Initialize(context, 2, Value::UINTEGER(0), Value::UINTEGER(NumericLimits<uint32_t>::Maximum()),
		                   bit_count);
		REQUIRE(filter->GetBuildStateSize() >= bit_count / 8);
		REQUIRE(filter->GetBuildStateSize() == PrefixRangeFilter::ExactBitmapSize(bit_count - 1));
		REQUIRE(PrefixRangeFilter::ExactBitmapSize(1ULL << 38) == 0);
	}

	SECTION("Numeric span at the budget has collisions") {
		auto filter = PrefixRangeFilter::CreatePrefixRangeFilter(LogicalType::BIGINT);
		filter->Initialize(context, 2, Value::BIGINT(0), Value::BIGINT(MAX_BITS), MAX_BITS);
		REQUIRE_FALSE(filter->IsInitialized());

		Vector keys(LogicalType::BIGINT, 2);
		{
			auto writer = FlatVector::Writer<int64_t>(keys, 2);
			writer.WriteValue(0);
			writer.WriteValue(MAX_BITS);
		}
		auto state = filter->InitializeBuildState(context);
		filter->InsertKeys(keys, *state);
		filter->MergeBuildState(std::move(state));
		Vector probe(Value::BIGINT(1), count_t(1));
		SelectionVector selection(1);
		REQUIRE(filter->LookupKeys(probe, selection, 1) == 1);
	}

	SECTION("Unshifted string prefixes still have collisions") {
		if (!PrefixRangeFilter::SupportedType(LogicalType::VARCHAR)) {
			return;
		}
		auto filter = PrefixRangeFilter::CreatePrefixRangeFilter(LogicalType::VARCHAR);
		filter->Initialize(context, 2, Value("same-a"), Value("same-z"), MAX_BITS);
		REQUIRE_FALSE(filter->IsInitialized());

		Vector keys(LogicalType::VARCHAR, 2);
		{
			auto writer = FlatVector::Writer<string_t>(keys, 2);
			writer.WriteValue(string_t("same-a"));
			writer.WriteValue(string_t("same-z"));
		}
		auto state = filter->InitializeBuildState(context);
		filter->InsertKeys(keys, *state);
		filter->MergeBuildState(std::move(state));
		Vector probe(Value("same-b"), count_t(1));
		SelectionVector selection(1);
		REQUIRE(filter->LookupKeys(probe, selection, 1) == 1);
	}
}

// A concurrent append can grow a scanned column past the row count captured at scan init, so the
// filter can be handed a vector holding more rows than count. The caller sizes result_sel to count
// only, so a lookup that runs to the end of the vector writes past the end of result_sel. That race
// cannot be driven from SQL, so the bound is asserted directly here.
TEST_CASE("Prefix range filter lookup is bounded by the filter count", "[filter][prefix_range]") {
	constexpr idx_t VECTOR_ROWS = STANDARD_VECTOR_SIZE;
	constexpr idx_t FILTER_ROWS = VECTOR_ROWS >= 64 ? VECTOR_ROWS / 64 : 1;
	constexpr idx_t NULL_ROW = FILTER_ROWS - 1;
	constexpr idx_t MAX_BITS = 1ULL << 26;

	DuckDB db(nullptr);
	Connection con(db);
	auto &context = *con.context;

	Vector keys(LogicalType::BIGINT, VECTOR_ROWS);
	auto key_data = FlatVector::GetDataMutable<int64_t>(keys);
	FlatVector::SetSize(keys, count_t(VECTOR_ROWS));

	for (idx_t i = 0; i < VECTOR_ROWS; i++) {
		key_data[i] = NumericCast<int64_t>(2 * i + 1);
	}
	auto filter = PrefixRangeFilter::CreatePrefixRangeFilter(LogicalType::BIGINT);
	filter->Initialize(context, VECTOR_ROWS, Value::BIGINT(1), Value::BIGINT(NumericCast<int64_t>(2 * VECTOR_ROWS - 1)),
	                   MAX_BITS);
	auto build_state = filter->InitializeBuildState(context);
	filter->InsertKeys(keys, *build_state);
	filter->MergeBuildState(std::move(build_state));

	// only the odd keys are in the bitmap, key 0 sits below its lower bound, and NULLs never match
	for (idx_t i = 0; i < VECTOR_ROWS; i++) {
		key_data[i] = NumericCast<int64_t>(i);
	}
	FlatVector::SetNull(keys, NULL_ROW, true);

	vector<idx_t> expected_rows;
	for (idx_t i = 0; i < FILTER_ROWS; i++) {
		if (i % 2 == 1 && i != NULL_ROW) {
			expected_rows.push_back(i);
		}
	}
	SelectionVector result_sel;
	result_sel.Initialize(FILTER_ROWS);
	auto found_count = filter->LookupKeys(keys, result_sel, FILTER_ROWS);
	REQUIRE(found_count == expected_rows.size());
	for (idx_t i = 0; i < found_count; i++) {
		REQUIRE(result_sel.get_index(i) == expected_rows[i]);
	}

	// the selection overload reports positions in sel rather than the row ids it selected
	SelectionVector input_sel;
	input_sel.Initialize(FILTER_ROWS);
	for (idx_t i = 0; i < FILTER_ROWS; i++) {
		input_sel.set_index(i, FILTER_ROWS - i - 1);
	}
	vector<idx_t> expected_positions;
	for (idx_t i = 0; i < FILTER_ROWS; i++) {
		const auto row = FILTER_ROWS - i - 1;
		if (row % 2 == 1 && row != NULL_ROW) {
			expected_positions.push_back(i);
		}
	}
	SelectionVector selected_sel;
	selected_sel.Initialize(FILTER_ROWS);
	auto selected_count = filter->LookupKeys(keys, input_sel, selected_sel, FILTER_ROWS);
	REQUIRE(selected_count == expected_positions.size());
	for (idx_t i = 0; i < selected_count; i++) {
		REQUIRE(selected_sel.get_index(i) == expected_positions[i]);
	}
}

TEST_CASE("Prefix range filter prune handles all-NULL and missing statistics", "[filter][prefix_range]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto &context = *con.context;

	Vector keys(LogicalType::BIGINT, 2);
	auto key_data = FlatVector::GetDataMutable<int64_t>(keys);
	FlatVector::SetSize(keys, count_t(2));
	key_data[0] = 1;
	key_data[1] = 100;

	auto filter = PrefixRangeFilter::CreatePrefixRangeFilter(LogicalType::BIGINT);
	filter->Initialize(context, 2, Value::BIGINT(1), Value::BIGINT(100), 1ULL << 26);
	auto build_state = filter->InitializeBuildState(context);
	filter->InsertKeys(keys, *build_state);
	filter->MergeBuildState(std::move(build_state));
	REQUIRE(filter->IsInitialized());

	auto make_expr = [](optional_ptr<PrefixRangeFilter> prf, PrefixRangeFilterMode mode) {
		vector<unique_ptr<Expression>> children;
		children.push_back(make_uniq<BoundReferenceExpression>(LogicalType::BIGINT, 0ULL));
		return make_uniq<BoundFunctionExpression>(
		    BoundScalarFunction(PrefixRangeScalarFun::GetFunction(LogicalType::BIGINT)), std::move(children),
		    make_uniq<PrefixRangeFunctionData>(prf, mode, "k", LogicalType::BIGINT, 0.0f, 0ULL));
	};

	auto prune = [](BoundFunctionExpression &expr, optional_ptr<const BaseStatistics> stats) {
		vector<optional_ptr<const BaseStatistics>> child_stats;
		child_stats.push_back(stats);
		FunctionStatisticsPruneInput input(expr, expr.BindInfo().get(), child_stats);
		return PrefixRangeScalarFun::FilterPrune(input);
	};

	auto all_null = BaseStatistics::CreateEmpty(LogicalType::BIGINT);
	all_null.SetHasNull();
	auto unknown = BaseStatistics::CreateUnknown(LogicalType::BIGINT);

	auto null_rejecting = make_expr(filter.get(), PrefixRangeFilterMode::MATCHES);
	REQUIRE(prune(*null_rejecting, &all_null) == FilterPropagateResult::FILTER_ALWAYS_FALSE);
	REQUIRE(prune(*null_rejecting, &unknown) == FilterPropagateResult::NO_PRUNING_POSSIBLE);
	REQUIRE(prune(*null_rejecting, nullptr) == FilterPropagateResult::NO_PRUNING_POSSIBLE);

	auto null_keeping = make_expr(filter.get(), PrefixRangeFilterMode::MATCHES_OR_NULL);
	REQUIRE(prune(*null_keeping, &all_null) == FilterPropagateResult::FILTER_ALWAYS_TRUE);
	REQUIRE(prune(*null_keeping, &unknown) == FilterPropagateResult::NO_PRUNING_POSSIBLE);

	auto anti = make_expr(filter.get(), PrefixRangeFilterMode::EXACT_MISSES);
	REQUIRE(prune(*anti, &all_null) == FilterPropagateResult::FILTER_ALWAYS_TRUE);
	REQUIRE(prune(*anti, &unknown) == FilterPropagateResult::NO_PRUNING_POSSIBLE);
	auto gap = BaseStatistics::CreateEmpty(LogicalType::BIGINT);
	gap.SetHasNoNull();
	NumericStats::SetMin(gap, Value::BIGINT(2));
	NumericStats::SetMax(gap, Value::BIGINT(99));
	REQUIRE(prune(*anti, &gap) == FilterPropagateResult::FILTER_ALWAYS_TRUE);
	gap.SetHasNull();
	REQUIRE(prune(*anti, &gap) == FilterPropagateResult::FILTER_ALWAYS_TRUE);
	REQUIRE(prune(*null_keeping, &gap) == FilterPropagateResult::NO_PRUNING_POSSIBLE);
	REQUIRE(prune(*null_rejecting, &gap) == FilterPropagateResult::FILTER_ALWAYS_FALSE);

	auto uninitialized = PrefixRangeFilter::CreatePrefixRangeFilter(LogicalType::BIGINT);
	auto no_build = make_expr(uninitialized.get(), PrefixRangeFilterMode::MATCHES);
	REQUIRE(prune(*no_build, &all_null) == FilterPropagateResult::NO_PRUNING_POSSIBLE);
}

static void TestStagedPrefixRangeLookup(ClientContext &context, const vector<Value> &build_values,
                                        const vector<pair<Value, bool>> &candidates, idx_t max_bits) {
	const auto &type = build_values.front().type();
	Vector build_keys(type, build_values.size());
	for (idx_t i = 0; i < build_values.size(); i++) {
		build_keys.SetValue(i, build_values[i]);
	}
	FlatVector::SetSize(build_keys, count_t(build_values.size()));
	auto filter = PrefixRangeFilter::CreatePrefixRangeFilter(type);
	filter->Initialize(context, build_values.size(), build_values.front(), build_values.back(), max_bits);
	REQUIRE(filter->GetBuildStateSize() >= 2 * 1024 * 1024);
	auto build_state = filter->InitializeBuildState(context);
	filter->InsertKeys(build_keys, *build_state);
	filter->MergeBuildState(std::move(build_state));

	for (idx_t count : {idx_t(0), idx_t(1), idx_t(127), idx_t(128), idx_t(129), idx_t(STANDARD_VECTOR_SIZE),
	                    idx_t(STANDARD_VECTOR_SIZE + 17)}) {
		for (bool has_nulls : {false, true}) {
			for (bool dictionary : {false, true}) {
				for (bool mapped : {false, true}) {
					CAPTURE(type, count, has_nulls, dictionary, mapped);
					const auto vector_rows = count + 19;
					Vector source(type, vector_rows);
					for (idx_t i = 0; i < vector_rows; i++) {
						source.SetValue(i, has_nulls && i % 8 == 7 ? Value(type)
						                                           : candidates[i % candidates.size()].first);
					}
					if (count >= 128) {
						// Ensure the sampled rows span both ends of the sparse bitmap.
						const auto step = count / 16;
						source.SetValue(dictionary != mapped ? vector_rows - 1 : 0, build_values.front());
						source.SetValue(dictionary != mapped ? vector_rows - 1 - step : step, build_values.back());
					}
					FlatVector::SetSize(source, count_t(vector_rows));
					SelectionVector dictionary_sel(vector_rows), input_sel(count), result_sel(count);
					for (idx_t i = 0; i < vector_rows; i++) {
						dictionary_sel.set_index(i, vector_rows - i - 1);
					}
					Vector keys(type);
					if (dictionary) {
						keys.Slice(source, dictionary_sel, vector_rows);
					} else {
						keys.Reference(source);
					}

					vector<idx_t> expected;
					for (idx_t i = 0; i < count; i++) {
						input_sel.set_index(i, vector_rows - i - 1);
						const auto row = mapped ? input_sel.get_index(i) : i;
						const auto value = keys.GetValue(row);
						if (value.IsNull()) {
							continue;
						}
						for (const auto &candidate : candidates) {
							if (candidate.second && value == candidate.first) {
								expected.push_back(i);
								break;
							}
						}
					}
					const auto found_count = mapped ? filter->LookupKeys(keys, input_sel, result_sel, count)
					                                : filter->LookupKeys(keys, result_sel, count);
					REQUIRE(found_count == expected.size());
					for (idx_t i = 0; i < found_count; i++) {
						REQUIRE(result_sel.get_index(i) == expected[i]);
					}
				}
			}
		}
	}
}

TEST_CASE("Prefix range staged lookup preserves validity and local positions", "[filter][prefix_range]") {
	DuckDB db(nullptr);
	Connection con(db);
	constexpr int64_t MIN_KEY = -5;
	constexpr int64_t MAX_KEY = MIN_KEY + (1 << 24) - 1;
	constexpr int64_t MID_KEY = MIN_KEY + (1 << 23);

	for (const auto &type : {LogicalType::BIGINT, LogicalType::INTEGER}) {
		auto value = [&](int64_t key) {
			return Value::BIGINT(key).DefaultCastAs(type);
		};
		TestStagedPrefixRangeLookup(*con.context, {value(MIN_KEY), value(MID_KEY), value(MAX_KEY)},
		                            {{value(MIN_KEY), true},
		                             {value(MAX_KEY), true},
		                             {value(MIN_KEY + 1), false},
		                             {value(MAX_KEY - 1), false},
		                             {value(MIN_KEY - 1), false},
		                             {value(MAX_KEY + 1), false},
		                             {value(MID_KEY), true}},
		                            1ULL << 24);
	}
}

TEST_CASE("Prefix range staged lookup handles unsigned bounds", "[filter][prefix_range]") {
	DuckDB db(nullptr);
	Connection con(db);
	constexpr uint64_t MAX_KEY = NumericLimits<uint64_t>::Maximum() - 1;
	constexpr uint64_t MIN_KEY = MAX_KEY - (1ULL << 24) + 1;
	constexpr uint64_t MID_KEY = MIN_KEY + (1ULL << 23);
	auto value = [](uint64_t key) {
		return Value::UBIGINT(key);
	};
	TestStagedPrefixRangeLookup(*con.context, {value(MIN_KEY), value(MID_KEY), value(MAX_KEY)},
	                            {{value(MIN_KEY), true},
	                             {value(MAX_KEY), true},
	                             {value(MIN_KEY + 1), false},
	                             {value(MAX_KEY - 1), false},
	                             {value(MIN_KEY - 1), false},
	                             {value(MAX_KEY + 1), false},
	                             {value(MID_KEY), true},
	                             {value(0), false}},
	                            1ULL << 24);
}

TEST_CASE("Prefix range staged lookup handles coarsened buckets", "[filter][prefix_range]") {
	DuckDB db(nullptr);
	Connection con(db);
	constexpr int64_t MIN_KEY = -5;
	constexpr int64_t MAX_KEY = MIN_KEY + (1 << 26) - 1;
	constexpr int64_t MID_KEY = MIN_KEY + (1 << 25);
	auto value = [](int64_t key) {
		return Value::BIGINT(key);
	};
	// Four adjacent keys share a bit: collisions may match, but out-of-range keys must not.
	TestStagedPrefixRangeLookup(*con.context, {value(MIN_KEY), value(MID_KEY), value(MAX_KEY)},
	                            {{value(MIN_KEY), true},
	                             {value(MAX_KEY), true},
	                             {value(MID_KEY), true},
	                             {value(MIN_KEY + 3), true},
	                             {value(MIN_KEY + 4), false},
	                             {value(MID_KEY - 1), false},
	                             {value(MID_KEY + 3), true},
	                             {value(MID_KEY + 4), false},
	                             {value(MAX_KEY - 3), true},
	                             {value(MAX_KEY - 4), false},
	                             {value(MIN_KEY - 1), false},
	                             {value(MAX_KEY + 1), false}},
	                            1ULL << 24);
}

TEST_CASE("Prefix range staged lookup handles string prefixes", "[filter][prefix_range]") {
	if (!PrefixRangeFilter::SupportedType(LogicalType::VARCHAR)) {
		return;
	}
	DuckDB db(nullptr);
	Connection con(db);
	// Suffixes beyond the four-byte prefix do not affect bitmap membership.
	TestStagedPrefixRangeLookup(*con.context, {Value("a"), Value("amiddle-key-is-long"), Value("b")},
	                            {{Value("a"), true},
	                             {Value("b"), true},
	                             {Value("amiddle-key-is-long"), true},
	                             {Value("amid-other"), true},
	                             {Value(string("a\0\0\0suffix", 10)), true},
	                             {Value("aardvark"), false},
	                             {Value("amie"), false},
	                             {Value("beyond"), false},
	                             {Value(string("a\0\0\1", 4)), false},
	                             {Value(""), false}},
	                            1ULL << 25);
}

TEST_CASE("Dense prefix range batches preserve bounds and selection positions", "[filter][prefix_range]") {
	DuckDB db(nullptr);
	Connection con(db);

	auto check = [&](auto min) {
		using T = decltype(min);
		const T max = static_cast<T>(min + 63);
		auto value = [](T key) {
			return Value::CreateValue<T>(key);
		};
		const auto min_value = value(min);
		const auto &type = min_value.type();

		Vector build(type, 64);
		for (idx_t i = 0; i < 64; i++) {
			build.SetValue(i, value(static_cast<T>(min + NumericCast<T>(i))));
		}
		FlatVector::SetSize(build, count_t(64));
		auto filter = PrefixRangeFilter::CreatePrefixRangeFilter(type);
		filter->Initialize(*con.context, build.size(), min_value, value(max), 64);
		auto state = filter->InitializeBuildState(*con.context);
		filter->InsertKeys(build, *state);
		filter->MergeBuildState(std::move(state));
		REQUIRE(filter->LookupRange(min_value, value(max)) == FilterPropagateResult::FILTER_ALWAYS_TRUE);

		const array<T, 5> pattern {T(min - 1), min, max, T(max + 1), T(min + 1)};
		Vector probe(type, 137);
		for (idx_t i = 0; i < 137; i++) {
			probe.SetValue(i, value(pattern[i % pattern.size()]));
		}
		FlatVector::SetSize(probe, count_t(137));
		for (idx_t count : {63, 64, 65, 131}) {
			CAPTURE(type, count);
			const auto sentinel = NumericLimits<sel_t>::Maximum();
			vector<sel_t> positions(count + 1, sentinel);
			SelectionVector result(positions.data(), count);
			const auto found = filter->LookupKeys(probe, result, count);
			idx_t expected_count = 0;
			for (idx_t i = 0; i < count; i++) {
				const auto key = pattern[i % pattern.size()];
				if (key >= min && key <= max) {
					REQUIRE(expected_count < found);
					REQUIRE(result.get_index(expected_count++) == i);
				}
			}
			REQUIRE(found == expected_count);
			REQUIRE(positions[count] == sentinel);
		}
	};
	check(int16_t(-32));
	check(NumericLimits<uint32_t>::Maximum() - 64);
	check(int64_t(-32));
	check(NumericLimits<uint64_t>::Maximum() - 64);
}

TEST_CASE("Dense numeric prefix filters prune only contained non-NULL ranges", "[filter][prefix_range]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto &context = *con.context;
	bool unsigned_keys = false;
	bool missing_bucket = false;
	SECTION("Signed bounds across zero") {
	}
	SECTION("Unsigned bounds near the maximum") {
		unsigned_keys = true;
	}
	SECTION("A missing bucket keeps row filtering") {
		missing_bucket = true;
	}

	const auto type = unsigned_keys ? LogicalType::UBIGINT : LogicalType::BIGINT;
	Vector keys(type, 65);
	Value min_value, max_value, before, after;
	if (unsigned_keys) {
		const auto start = NumericLimits<uint64_t>::Maximum() - 65;
		auto writer = FlatVector::Writer<uint64_t>(keys, 65);
		for (idx_t i = 0; i < 65; i++) {
			writer.WriteValue(start + i);
		}
		min_value = Value::UBIGINT(start);
		max_value = Value::UBIGINT(start + 64);
		before = Value::UBIGINT(start - 1);
		after = Value::UBIGINT(start + 65);
	} else {
		auto writer = FlatVector::Writer<int64_t>(keys, 65);
		for (idx_t i = 0; i < 65; i++) {
			if (missing_bucket && i == 32) {
				writer.WriteNull();
			} else {
				writer.WriteValue(NumericCast<int64_t>(i) - 32);
			}
		}
		min_value = Value::BIGINT(-32);
		max_value = Value::BIGINT(32);
		before = Value::BIGINT(-33);
		after = Value::BIGINT(33);
	}

	auto filter = PrefixRangeFilter::CreatePrefixRangeFilter(type);
	filter->Initialize(context, keys.size(), min_value, max_value, 128);
	auto state = filter->InitializeBuildState(context);
	filter->InsertKeys(keys, *state);
	filter->MergeBuildState(std::move(state));
	const auto contained =
	    missing_bucket ? FilterPropagateResult::NO_PRUNING_POSSIBLE : FilterPropagateResult::FILTER_ALWAYS_TRUE;
	REQUIRE(filter->LookupRange(min_value, max_value) == contained);
	REQUIRE(filter->LookupRange(before, max_value) == FilterPropagateResult::NO_PRUNING_POSSIBLE);
	REQUIRE(filter->LookupRange(min_value, after) == FilterPropagateResult::NO_PRUNING_POSSIBLE);
	REQUIRE(filter->LookupRange(before, before) == FilterPropagateResult::FILTER_ALWAYS_FALSE);
	REQUIRE(filter->LookupRange(after, after) == FilterPropagateResult::FILTER_ALWAYS_FALSE);

	for (bool anti : {false, true}) {
		vector<unique_ptr<Expression>> children;
		children.push_back(make_uniq<BoundReferenceExpression>(type, idx_t(0)));
		auto mode = anti ? PrefixRangeFilterMode::EXACT_MISSES : PrefixRangeFilterMode::MATCHES;
		auto expression = make_uniq<BoundFunctionExpression>(
		    BoundScalarFunction(PrefixRangeScalarFun::GetFunction(type)), std::move(children),
		    make_uniq<PrefixRangeFunctionData>(filter.get(), mode, "k", type, 0.0f, idx_t(0)));
		auto stats = BaseStatistics::CreateEmpty(type);
		stats.SetHasNoNull();
		NumericStats::SetMin(stats, min_value);
		NumericStats::SetMax(stats, max_value);
		vector<optional_ptr<const BaseStatistics>> child_stats {&stats};
		FunctionStatisticsPruneInput input(*expression, expression->BindInfo().get(), child_stats);
		const auto expected = anti && !missing_bucket ? FilterPropagateResult::FILTER_ALWAYS_FALSE : contained;
		REQUIRE(PrefixRangeScalarFun::FilterPrune(input) == expected);
		stats.SetHasNull();
		REQUIRE(PrefixRangeScalarFun::FilterPrune(input) == FilterPropagateResult::NO_PRUNING_POSSIBLE);
	}
}
