#include <gtest/gtest.h>

#include <algorithm>
#include <set>
#include <thread>

#include "hve/storage/crc32c.hpp"
#include "hve/storage/errors.hpp"
#include "hve/storage/wal.hpp"
#include "test_util.hpp"

using namespace hve;
using hve::test::TempDir;
namespace fs = std::filesystem;

TEST(Crc32c, KnownVectors) {
    EXPECT_EQ(crc32c("123456789", 9), 0xE3069283u);  // standard check value
    EXPECT_EQ(crc32c("", 0), 0u);
    const std::string s = "The quick brown fox jumps over the lazy dog";
    const auto whole = crc32c(s.data(), s.size());
    const auto chained = crc32c(s.data() + 10, s.size() - 10, crc32c(s.data(), 10));
    EXPECT_EQ(whole, chained);
}

TEST(Wal, AppendAndReplay) {
    TempDir d;
    {
        auto r = Wal::open(d.path());
        EXPECT_TRUE(r.records.empty());
        for (int i = 1; i <= 100; ++i) {
            EXPECT_EQ(r.wal->append(RecordType::Upsert, "payload-" + std::to_string(i)), Lsn(i));
        }
        EXPECT_EQ(r.wal->durable_lsn(), 100u);
    }
    auto r = Wal::open(d.path());
    ASSERT_EQ(r.records.size(), 100u);
    for (int i = 0; i < 100; ++i) {
        EXPECT_EQ(r.records[i].lsn, Lsn(i + 1));
        EXPECT_EQ(r.records[i].payload, "payload-" + std::to_string(i + 1));
    }
    EXPECT_EQ(r.wal->append(RecordType::Delete, "x"), 101u);  // numbering continues
}

TEST(Wal, EmptyAndBinaryPayloads) {
    TempDir d;
    std::string bin(1000, '\0');
    for (std::size_t i = 0; i < bin.size(); ++i) bin[i] = static_cast<char>(i * 7);
    {
        auto r = Wal::open(d.path());
        r.wal->append(RecordType::Upsert, "");
        r.wal->append(RecordType::Delete, bin);
    }
    auto r = Wal::open(d.path());
    ASSERT_EQ(r.records.size(), 2u);
    EXPECT_EQ(r.records[0].payload, "");
    EXPECT_EQ(r.records[1].type, RecordType::Delete);
    EXPECT_EQ(r.records[1].payload, bin);
}

TEST(Wal, TornTailIsCutOffAndLogContinues) {
    TempDir d;
    fs::path seg;
    {
        auto r = Wal::open(d.path());
        for (int i = 0; i < 10; ++i) r.wal->append(RecordType::Upsert, "rec");
        seg = r.wal->segments().back();
    }
    // A crash in the middle of writing record 11: only part of its header made it.
    hve::test::append_bytes(seg, std::string("\x20\x00\x00\x00\x11\x22", 6));
    {
        auto r = Wal::open(d.path());
        EXPECT_EQ(r.records.size(), 10u);
        EXPECT_EQ(r.truncated_bytes, 6u);
        EXPECT_EQ(r.wal->append(RecordType::Upsert, "after"), 11u);
    }
    auto r = Wal::open(d.path());
    ASSERT_EQ(r.records.size(), 11u);
    EXPECT_EQ(r.records.back().payload, "after");
    EXPECT_EQ(r.truncated_bytes, 0u);
}

TEST(Wal, BadChecksumInLastRecordDropsOnlyThatRecord) {
    TempDir d;
    fs::path seg;
    {
        auto r = Wal::open(d.path());
        for (int i = 0; i < 5; ++i) r.wal->append(RecordType::Upsert, "abcdefgh");
        seg = r.wal->segments().back();
    }
    hve::test::flip_byte(seg, fs::file_size(seg) - 2);  // inside the last payload
    auto r = Wal::open(d.path());
    EXPECT_EQ(r.records.size(), 4u);
    EXPECT_GT(r.truncated_bytes, 0u);
}

TEST(Wal, DamageInOlderSegmentIsReportedAsCorruption) {
    TempDir d;
    WalOptions o;
    o.segment_bytes = 200;  // a few records per segment
    {
        auto r = Wal::open(d.path(), o);
        for (int i = 0; i < 50; ++i) r.wal->append(RecordType::Upsert, "0123456789");
        ASSERT_GE(r.wal->segments().size(), 3u);
    }
    std::vector<fs::path> segs;
    for (auto& e : fs::directory_iterator(d.path())) segs.push_back(e.path());
    std::sort(segs.begin(), segs.end());
    hve::test::flip_byte(segs[0], 20);
    EXPECT_THROW(Wal::open(d.path(), o), CorruptionError);
}

TEST(Wal, RotationAndTruncation) {
    TempDir d;
    WalOptions o;
    o.segment_bytes = 256;
    {
        auto r = Wal::open(d.path(), o);
        for (int i = 0; i < 100; ++i) r.wal->append(RecordType::Upsert, "some payload");
        const auto before = r.wal->segments().size();
        ASSERT_GE(before, 5u);
        const auto removed = r.wal->truncate_through(50);
        EXPECT_GT(removed, 0u);
        EXPECT_EQ(r.wal->segments().size(), before - removed);
    }
    auto r = Wal::open(d.path(), o);
    ASSERT_FALSE(r.records.empty());
    EXPECT_LE(r.records.front().lsn, 51u);  // nothing after 50 was dropped
    EXPECT_EQ(r.records.back().lsn, 100u);
}

TEST(Wal, AdvanceToSkipsAheadAfterSnapshot) {
    TempDir d;
    {
        auto r = Wal::open(d.path());
        r.wal->append(RecordType::Upsert, "a");
        r.wal->advance_to(500);
        EXPECT_EQ(r.wal->append(RecordType::Upsert, "b"), 501u);
    }
    auto r = Wal::open(d.path());
    ASSERT_EQ(r.records.size(), 1u);
    EXPECT_EQ(r.records[0].lsn, 501u);
}

class WalPolicy : public ::testing::TestWithParam<SyncPolicy> {};

TEST_P(WalPolicy, ConcurrentWritersGetUniqueContiguousLsns) {
    TempDir d;
    WalOptions o;
    o.sync = GetParam();
    o.segment_bytes = 4096;
    constexpr int kThreads = 8, kPer = 200;
    {
        auto r = Wal::open(d.path(), o);
        std::vector<std::thread> ts;
        for (int t = 0; t < kThreads; ++t) {
            ts.emplace_back([&, t] {
                for (int i = 0; i < kPer; ++i) {
                    r.wal->append(RecordType::Upsert, std::to_string(t) + ":" + std::to_string(i));
                }
            });
        }
        for (auto& t : ts) t.join();
        EXPECT_EQ(r.wal->durable_lsn(), Lsn(kThreads * kPer));
    }
    auto r = Wal::open(d.path(), o);
    ASSERT_EQ(r.records.size(), std::size_t(kThreads * kPer));
    std::set<std::string> seen;
    for (std::size_t i = 0; i < r.records.size(); ++i) {
        EXPECT_EQ(r.records[i].lsn, Lsn(i + 1));
        seen.insert(r.records[i].payload);
    }
    EXPECT_EQ(seen.size(), std::size_t(kThreads * kPer));
}

INSTANTIATE_TEST_SUITE_P(AllPolicies, WalPolicy,
                         ::testing::Values(SyncPolicy::Always, SyncPolicy::GroupCommit, SyncPolicy::Never));
