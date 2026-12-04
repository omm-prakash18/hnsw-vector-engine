#include <gtest/gtest.h>

#include <sstream>

#include "hve/hnsw/hnsw.hpp"
#include "hve/storage/snapshot.hpp"
#include "test_util.hpp"

using namespace hve;
using hve::test::TempDir;
using hve::test::vec_for;
namespace fs = std::filesystem;

TEST(HnswSaveLoad, RoundTripKeepsResults) {
    Hnsw a(16, Metric::L2);
    for (std::size_t i = 0; i < 3000; ++i) a.insert(vec_for(i, 16));
    for (Id i = 0; i < 3000; i += 10) a.mark_deleted(i);

    std::stringstream buf;
    a.save(buf);
    auto b = Hnsw::load(buf);

    EXPECT_EQ(b->size(), a.size());
    EXPECT_EQ(b->deleted_count(), a.deleted_count());
    EXPECT_EQ(b->max_level(), a.max_level());
    EXPECT_EQ(b->check_invariants(), "");
    for (std::size_t q = 0; q < 50; ++q) {
        const auto query = vec_for(100000 + q, 16);
        const auto ra = a.search(query, 10);
        const auto rb = b->search(query, 10);
        ASSERT_EQ(ra.size(), rb.size());
        for (std::size_t i = 0; i < ra.size(); ++i) EXPECT_EQ(ra[i].id, rb[i].id);
    }
    EXPECT_EQ(b->get_vector(1234), a.get_vector(1234));
}

TEST(HnswSaveLoad, LoadedIndexContinuesExactlyLikeTheOriginal) {
    Hnsw a(8, Metric::Cosine);
    for (std::size_t i = 0; i < 500; ++i) a.insert(vec_for(i, 8));
    std::stringstream buf;
    a.save(buf);
    auto b = Hnsw::load(buf);
    // RNG state was saved, so the same new inserts give the same levels and links.
    for (std::size_t i = 500; i < 1000; ++i) {
        a.insert(vec_for(i, 8));
        b->insert(vec_for(i, 8));
    }
    for (Id i = 0; i < 1000; i += 13) {
        EXPECT_EQ(a.level_of(i), b->level_of(i));
        EXPECT_EQ(a.neighbors(i, 0), b->neighbors(i, 0));
    }
}

TEST(HnswSaveLoad, EmptyIndex) {
    Hnsw a(4, Metric::Dot);
    std::stringstream buf;
    a.save(buf);
    auto b = Hnsw::load(buf);
    EXPECT_EQ(b->size(), 0u);
    EXPECT_EQ(b->metric(), Metric::Dot);
    b->insert(vec_for(1, 4));
    EXPECT_EQ(b->search(vec_for(1, 4), 1).size(), 1u);
}

TEST(HnswSaveLoad, TruncatedOrGarbageDataThrows) {
    Hnsw a(8, Metric::L2);
    for (std::size_t i = 0; i < 200; ++i) a.insert(vec_for(i, 8));
    std::stringstream buf;
    a.save(buf);
    const std::string full = buf.str();

    std::stringstream cut(full.substr(0, full.size() / 2));
    EXPECT_THROW(Hnsw::load(cut), std::runtime_error);

    std::stringstream junk(std::string(1000, 'x'));
    EXPECT_THROW(Hnsw::load(junk), std::runtime_error);
}

TEST(HnswSaveLoad, RefusesToSaveWithUnfilledReservedIds) {
    Hnsw a(4, Metric::L2);
    a.insert(vec_for(0, 4));
    a.reserve(2);
    std::stringstream buf;
    EXPECT_THROW(a.save(buf), std::logic_error);
}

namespace {
SnapshotPart text_part(const std::string& name, const std::string& body) {
    return {name, [body](std::ostream& o) { o << body; }};
}
}  // namespace

TEST(Snapshot, WriteVerifyList) {
    TempDir d;
    write_snapshot(d.path(), 10, {text_part("a.bin", "hello"), text_part("b.bin", "world")});
    write_snapshot(d.path(), 20, {text_part("a.bin", "newer")});
    const auto all = list_snapshots(d.path());
    ASSERT_EQ(all.size(), 2u);
    EXPECT_EQ(all[0].lsn, 20u);  // newest first
    EXPECT_TRUE(verify_snapshot(all[0]));
    EXPECT_TRUE(verify_snapshot(all[1]));
    auto latest = latest_valid_snapshot(d.path());
    ASSERT_TRUE(latest);
    EXPECT_EQ(latest->lsn, 20u);
}

TEST(Snapshot, DamagedNewestFallsBackToOlder) {
    TempDir d;
    write_snapshot(d.path(), 10, {text_part("a.bin", "old data")});
    auto s20 = write_snapshot(d.path(), 20, {text_part("a.bin", "new data")});
    hve::test::flip_byte(s20.dir / "a.bin", 2);

    std::string why;
    EXPECT_FALSE(verify_snapshot(s20, &why));
    EXPECT_NE(why.find("checksum"), std::string::npos);

    std::vector<std::string> skipped;
    auto latest = latest_valid_snapshot(d.path(), &skipped);
    ASSERT_TRUE(latest);
    EXPECT_EQ(latest->lsn, 10u);
    EXPECT_EQ(skipped.size(), 1u);
}

TEST(Snapshot, MissingOrTruncatedManifestIsInvalid) {
    TempDir d;
    auto s = write_snapshot(d.path(), 5, {text_part("a.bin", "x")});
    fs::resize_file(s.dir / "MANIFEST", 20);
    EXPECT_FALSE(verify_snapshot(s));
    fs::remove(s.dir / "MANIFEST");
    EXPECT_FALSE(verify_snapshot(s));
    EXPECT_FALSE(latest_valid_snapshot(d.path()));
}

TEST(Snapshot, TempFoldersAreIgnoredAndCleaned) {
    TempDir d;
    fs::create_directories(d.path() / "snapshot-tmp-00000000000000000099");
    EXPECT_TRUE(list_snapshots(d.path()).empty());
    remove_temp_snapshots(d.path());
    EXPECT_FALSE(fs::exists(d.path() / "snapshot-tmp-00000000000000000099"));
}

TEST(Snapshot, Prune) {
    TempDir d;
    for (Lsn l : {1, 2, 3, 4}) write_snapshot(d.path(), l, {text_part("a.bin", "x")});
    EXPECT_EQ(prune_snapshots(d.path(), 2), 2u);
    const auto all = list_snapshots(d.path());
    ASSERT_EQ(all.size(), 2u);
    EXPECT_EQ(all[0].lsn, 4u);
    EXPECT_EQ(all[1].lsn, 3u);
}
