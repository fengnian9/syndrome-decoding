// Search the course's rate-1/2 SD instances using Stern's two-list method.
// Usage: stern INSTANCE SEED THREADS SECONDS (the solution goes to stdout).
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using Word = std::uint64_t;
using Bits = std::array<Word, 4>;
using Clock = std::chrono::steady_clock;

Bits add(Bits a, const Bits& b) {
    for (size_t i = 0; i < a.size(); ++i) a[i] ^= b[i];
    return a;
}

bool bit(const Bits& a, int i) { return (a[i / 64] >> (i % 64)) & 1; }

struct Instance {
    int n, m, w;
    std::vector<Bits> cols;
    Bits syndrome;
};

Instance load(const char* path) {
    std::ifstream input(path);
    std::vector<std::string> data;
    for (std::string line; std::getline(input, line); ) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty() && line.front() != '#') data.push_back(line);
    }
    Instance inst{};
    inst.n = std::stoi(data.at(0));
    inst.w = std::stoi(data.at(2));
    inst.m = inst.n / 2;
    if (inst.n % 2 || inst.n < 10 || inst.n > 512 || int(data.size()) != inst.m + 4)
        throw std::runtime_error("Expected even rate-1/2 instance, 10 <= n <= 512");
    for (int j = 0; j <= inst.m; ++j) {
        const auto& line = data.at(3 + j);
        if (int(line.size()) != inst.m || line.find_first_not_of("01") != std::string::npos)
            throw std::runtime_error("Invalid matrix or syndrome");
        Bits col{};
        for (int i = 0; i < inst.m; ++i)
            if (line[i] == '1') col[i / 64] |= Word(1) << (i % 64);
        if (j == inst.m) inst.syndrome = col;
        else inst.cols.push_back(col);
    }
    return inst;
}

struct Pair { Bits sum; int i, j, next; };

void search(const Instance& inst, Word seed, Clock::time_point deadline,
            std::atomic<bool>& found, std::atomic<Word>& total) {
    std::mt19937_64 rng(seed);
    const int m = inst.m, half = m / 2;
    auto cols = inst.cols;
    Bits syndrome = inst.syndrome;
    std::vector<int> basis(m), outside(m);
    std::iota(basis.begin(), basis.end(), 0);
    std::iota(outside.begin(), outside.end(), m);
    const int entries = half * (half - 1) / 2;
    int window = 1;
    while ((1 << window) < entries && window < m) ++window;
    const int mask = (1 << window) - 1;
    std::vector<int> head(mask + 1);
    std::vector<Pair> pairs(entries);
    Word rounds = 0;
    while (!found.load(std::memory_order_relaxed) && Clock::now() < deadline) {
        // Changing a pivot column updates every coordinate by one conditional XOR.
        for (int step = 0; step < (rounds ? 6 : m); ++step) {
            int r = rng() % (step == 0 ? window : m);
            int j = rng() % m;
            if (!bit(cols[j], r)) continue;
            Bits old = cols[j], delta = old;
            delta[r / 64] ^= Word(1) << (r % 64);
            for (auto& col : cols) if (bit(col, r)) col = add(col, delta);
            if (bit(syndrome, r)) syndrome = add(syndrome, delta);
            cols[j] = old;
            std::swap(basis[r], outside[j]);
        }
        ++rounds;
        std::fill(head.begin(), head.end(), -1);
        int count = 0;
        for (int i = 0; i < half; ++i) for (int j = 0; j < i; ++j) {
            Bits sum = add(cols[i], cols[j]);
            int key = sum[0] & mask;
            pairs[count] = {sum, i, j, head[key]};
            head[key] = count++;
        }
        for (int i = half; i < m; ++i) {
            Bits target = add(syndrome, cols[i]);
            for (int j = half; j < i; ++j) {
                Bits right = add(target, cols[j]);
                for (int p = head[right[0] & mask]; p >= 0; p = pairs[p].next) {
                    Bits residual = add(right, pairs[p].sum);
                    int weight = 4;
                    for (Word x : residual) weight += __builtin_popcountll(x);
                    if (weight > inst.w) continue;
                    std::string solution(inst.n, '0');
                    for (int t : {i, j, pairs[p].i, pairs[p].j}) solution[outside[t]] = '1';
                    for (int t = 0; t < m; ++t) if (bit(residual, t)) solution[basis[t]] = '1';
                    if (!found.exchange(true)) {
                        std::cout << solution << '\n';
                        std::cerr << "winning_seed=" << seed << " winning_round=" << rounds << " weight=" << weight << '\n';
                    }
                    total += rounds;
                    return;
                }
            }
        }
    }
    total += rounds;
}

int main(int argc, char** argv) try {
    if (argc != 5) throw std::runtime_error("Usage: stern INSTANCE SEED THREADS SECONDS");
    Instance inst = load(argv[1]);
    Word seed = std::stoull(argv[2]);
    int threads = std::stoi(argv[3]), seconds = std::stoi(argv[4]);
    if (threads < 1 || seconds < 1) throw std::runtime_error("Invalid search budget");
    auto start = Clock::now();
    std::atomic<bool> found{false};
    std::atomic<Word> total{0};
    std::vector<std::thread> workers;
    for (int i = 0; i < threads; ++i)
        workers.emplace_back(search, std::cref(inst), seed + i, start + std::chrono::seconds(seconds),
                             std::ref(found), std::ref(total));
    for (auto& worker : workers) worker.join();
    std::cerr << "rounds=" << total << " seconds=" << std::chrono::duration<double>(Clock::now()-start).count() << '\n';
    return found ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 2;
}
