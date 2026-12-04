#include <gtest/gtest.h>

#include <thread>

#include "hve/storage/durable_hnsw.hpp"
#include "hve/storage/errors.hpp"
#include "test_util.hpp"

#if defined(__linux__)
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace hve;
using hve::test::TempDir;
using hve::test::vec_for;
namespace fs = std::filesystem;

namespace {
constexpr std::size_t kDim = 16;

void expect_holds(const DurableHnsw& d, std::size_t first, std::size_t last) {
    for (std::size_t i = first; i < last; ++i) {
        ASSERT_EQ(d.index().get_vector(static_cast<Id>(i)), vec_for(i, kDim)) << "id " << i;
    }
}

DurableOptions small_segments() {
    DurableOptions o;
    o.wal.segment_bytes = 16 * 1024;
    return o;
}
}  // namespace

TEST(Durable, ReopenReplaysWal) {
    TempDir d;
    {
        auto idx = DurableHnsw::open(d.path(), kDim, Metric::L2);
        for (std::size_t i = 0; i < 500; ++i) EXPECT_EQ(idx->insert(vec_for(i, kDim)), Id(i));
    }
    auto idx = DurableHnsw::open(d.path(), kDim, Metric::L2);
    EXPECT_EQ(idx->recovery().snapshot_lsn, 0u);
    EXPECT_EQ(idx->recovery().replayed_records, 500u);
    EXPECT_EQ(idx->index().size(), 500u);
    expect_holds(*idx, 0, 500);
    EXPECT_EQ(idx->index().check_invariants(), "");
    EXPECT_EQ(idx->search(vec_for(42, kDim), 1).front().id, 42u);
}

TEST(Durable, BatchesAndDeletesSurviveRestart) {
    TempDir d;
    {
        auto idx = DurableHnsw::open(d.path(), kDim, Metric::L2);
        std::vector<std::vector<float>> batch;
        for (std::size_t i = 0; i < 300; ++i) batch.push_back(vec_for(i, kDim));
        const auto ids = idx->insert_batch(batch);
        ASSERT_EQ(ids.size(), 300u);
        EXPECT_EQ(ids.front(), 0u);
        EXPECT_EQ(ids.back(), 299u);
        EXPECT_EQ(idx->remove({5, 6, 7}), 3u);
        EXPECT_EQ(idx->remove({5}), 0u);  // already gone
    }
    auto idx = DurableHnsw::open(d.path(), kDim, Metric::L2);
    EXPECT_EQ(idx->index().size(), 300u);
    EXPECT_TRUE(idx->index().is_deleted(6));
    EXPECT_FALSE(idx->index().is_deleted(8));
    EXPECT_EQ(idx->index().deleted_count(), 3u);
    for (const auto& h : idx->search(vec_for(6, kDim), 5)) EXPECT_NE(h.id, 6u);
}

TEST(Durable, SnapshotPlusWalTail) {
    TempDir d;
    {
        auto idx = DurableHnsw::open(d.path(), kDim, Metric::L2, {}, small_segments());
        for (std::size_t i = 0; i < 400; ++i) idx->insert(vec_for(i, kDim));
        EXPECT_EQ(idx->snapshot(), 400u);
        for (std::size_t i = 400; i < 600; ++i) idx->insert(vec_for(i, kDim));
    }
    auto idx = DurableHnsw::open(d.path(), kDim, Metric::L2, {}, small_segments());
    EXPECT_EQ(idx->recovery().snapshot_lsn, 400u);
    EXPECT_EQ(idx->recovery().replayed_records, 200u);
    EXPECT_EQ(idx->index().size(), 600u);
    expect_holds(*idx, 0, 600);
    EXPECT_EQ(idx->index().check_invariants(), "");
    // New writes continue the numbering.
    EXPECT_EQ(idx->insert(vec_for(600, kDim)), 600u);
    EXPECT_EQ(idx->last_lsn(), 601u);
}

TEST(Durable, SnapshotsTrimTheWal) {
    TempDir d;
    auto idx = DurableHnsw::open(d.path(), kDim, Metric::L2, {}, small_segments());
    for (std::size_t i = 0; i < 2000; ++i) idx->insert(vec_for(i, kDim));
    const auto before = idx->wal_segments().size();
    ASSERT_GE(before, 5u);
    idx->snapshot();
    for (std::size_t i = 2000; i < 2100; ++i) idx->insert(vec_for(i, kDim));
    idx->snapshot();
    // Only the WAL after the older of the two kept snapshots remains.
    EXPECT_LT(idx->wal_segments().size(), before);
    EXPECT_EQ(list_snapshots(d.path()).size(), 2u);
}

TEST(Durable, DamagedSnapshotFallsBackToOlderOneAndLongerReplay) {
    TempDir d;
    {
        auto idx = DurableHnsw::open(d.path(), kDim, Metric::L2, {}, small_segments());
        for (std::size_t i = 0; i < 300; ++i) idx->insert(vec_for(i, kDim));
        idx->snapshot();  // lsn 300
        for (std::size_t i = 300; i < 500; ++i) idx->insert(vec_for(i, kDim));
        idx->snapshot();  // lsn 500
        for (std::size_t i = 500; i < 550; ++i) idx->insert(vec_for(i, kDim));
    }
    const auto snaps = list_snapshots(d.path());
    ASSERT_EQ(snaps.size(), 2u);
    hve::test::flip_byte(snaps[0].dir / "graph.bin", 100);  // damage the newest

    auto idx = DurableHnsw::open(d.path(), kDim, Metric::L2, {}, small_segments());
    EXPECT_EQ(idx->recovery().snapshot_lsn, 300u);
    EXPECT_EQ(idx->recovery().skipped_snapshots.size(), 1u);
    EXPECT_EQ(idx->recovery().replayed_records, 250u);
    EXPECT_EQ(idx->index().size(), 550u);
    expect_holds(*idx, 0, 550);
}

TEST(Durable, TornWalTailLosesOnlyTheUnfinishedRecord) {
    TempDir d;
    {
        auto idx = DurableHnsw::open(d.path(), kDim, Metric::L2);
        for (std::size_t i = 0; i < 100; ++i) idx->insert(vec_for(i, kDim));
    }
    fs::path last;
    for (auto& e : fs::directory_iterator(d.path() / "wal")) last = std::max(last, e.path());
    hve::test::append_bytes(last, std::string("\x50\x00\x00\x00garbage", 11));

    auto idx = DurableHnsw::open(d.path(), kDim, Metric::L2);
    EXPECT_EQ(idx->recovery().truncated_bytes, 11u);
    EXPECT_EQ(idx->index().size(), 100u);
    expect_holds(*idx, 0, 100);
}

TEST(Durable, SnapshotWithoutWalStillOpens) {
    TempDir d;
    {
        auto idx = DurableHnsw::open(d.path(), kDim, Metric::L2);
        for (std::size_t i = 0; i < 50; ++i) idx->insert(vec_for(i, kDim));
        idx->snapshot();
    }
    fs::remove_all(d.path() / "wal");  // e.g. the WAL disk was replaced
    {
        auto idx = DurableHnsw::open(d.path(), kDim, Metric::L2);
        EXPECT_EQ(idx->index().size(), 50u);
        EXPECT_EQ(idx->insert(vec_for(50, kDim)), 50u);
        EXPECT_EQ(idx->last_lsn(), 51u);
    }
    auto idx = DurableHnsw::open(d.path(), kDim, Metric::L2);
    EXPECT_EQ(idx->index().size(), 51u);
    expect_holds(*idx, 0, 51);
}

TEST(Durable, MismatchedConfigIsRejected) {
    TempDir d;
    { auto idx = DurableHnsw::open(d.path(), kDim, Metric::L2); }
    EXPECT_THROW(DurableHnsw::open(d.path(), kDim + 1, Metric::L2), std::invalid_argument);
    EXPECT_THROW(DurableHnsw::open(d.path(), kDim, Metric::Cosine), std::invalid_argument);
}

TEST(Durable, StoredParamsWin) {
    TempDir d;
    HnswParams p;
    p.m = 8;
    p.m0 = 16;
    { auto idx = DurableHnsw::open(d.path(), kDim, Metric::L2, p); }
    auto idx = DurableHnsw::open(d.path(), kDim, Metric::L2);  // defaults requested
    EXPECT_EQ(idx->index().params().m, 8u);
}

TEST(Durable, ConcurrentWritersThenRestart) {
    TempDir d;
    constexpr int kThreads = 6, kPer = 150;
    std::vector<std::vector<std::pair<Id, std::size_t>>> got(kThreads);
    {
        auto idx = DurableHnsw::open(d.path(), kDim, Metric::L2, {}, small_segments());
        std::vector<std::thread> ts;
        for (int t = 0; t < kThreads; ++t) {
            ts.emplace_back([&, t] {
                for (int i = 0; i < kPer; ++i) {
                    const std::size_t key = static_cast<std::size_t>(t) * 100000 + i;
                    got[t].push_back({idx->insert(vec_for(key, kDim)), key});
                    if (t == 0 && i == kPer / 2) idx->snapshot();  // snapshot while others write
                }
            });
        }
        for (auto& t : ts) t.join();
    }
    auto idx = DurableHnsw::open(d.path(), kDim, Metric::L2, {}, small_segments());
    EXPECT_EQ(idx->index().size(), std::size_t(kThreads * kPer));
    EXPECT_EQ(idx->index().check_invariants(), "");
    for (const auto& per : got) {
        for (const auto& [id, key] : per) EXPECT_EQ(idx->index().get_vector(id), vec_for(key, kDim));
    }
}

#if defined(__linux__)
// The real thing: a child process inserts as fast as it can and reports each acknowledged
// id through a pipe; the parent kills it with SIGKILL mid-stream, then reopens the index.
// Every acknowledged insert must be there with the right vector.
TEST(Durable, SurvivesSigkill) {
    TempDir d;
    int fds[2];
    ASSERT_EQ(pipe(fds), 0);
    const pid_t pid = fork();
    ASSERT_GE(pid, 0);
    if (pid == 0) {
        close(fds[0]);
        auto idx = DurableHnsw::open(d.path(), kDim, Metric::L2, {}, small_segments());
        for (std::uint32_t i = 0;; ++i) {
            const Id id = idx->insert(vec_for(i, kDim));
            if (i % 97 == 0) idx->snapshot();
            if (write(fds[1], &id, sizeof(id)) != sizeof(id)) _exit(1);
        }
    }
    close(fds[1]);
    std::int64_t acked = -1;
    Id id;
    while (acked < 400 && read(fds[0], &id, sizeof(id)) == sizeof(id)) acked = id;
    kill(pid, SIGKILL);
    while (read(fds[0], &id, sizeof(id)) == sizeof(id)) acked = id;  // drain what was sent
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    ASSERT_TRUE(WIFSIGNALED(status));
    ASSERT_GE(acked, 400);

    auto idx = DurableHnsw::open(d.path(), kDim, Metric::L2, {}, small_segments());
    EXPECT_GE(idx->index().size(), static_cast<std::size_t>(acked + 1));
    expect_holds(*idx, 0, static_cast<std::size_t>(acked + 1));
    EXPECT_EQ(idx->index().check_invariants(), "");
}
#endif
