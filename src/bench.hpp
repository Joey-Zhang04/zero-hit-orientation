#pragma once
#include "graph.hpp"
#include <sys/resource.h>
enum Policy { Static, Unlimited, Fifo, Random, Mark, Lru };
struct Method {
  string name;
  Policy policy;
  int k;
};
vector<Method> methods(int a) {
  return {{"static_degen", Static, 0},  {"ivme_static", Static, 0},
          {"static_degree", Static, 0}, {"prefix_freq_static", Static, 0},
          {"oracle_freq", Static, 0},   {"unbounded_flip", Unlimited, 0},
          {"hf_fifo_a", Fifo, a},       {"hf_fifo", Fifo, 2 * a},
          {"hf_fifo_4a", Fifo, 4 * a},  {"hf_rand", Random, 2 * a},
          {"hf_mark_ts_a", Mark, a},    {"hf_mark_ts", Mark, 2 * a}};
}
struct Segment {
  int start = 0, len = 0, cap = 0, rd = 0;
};
struct Layout {
  vector<Segment> h, c;
  vector<int> slots, ts, epoch;
  size_t bytes() const {
    return (h.size() + c.size()) * sizeof(Segment) +
           (slots.size() + ts.size() + epoch.size()) * sizeof(int);
  }
  int &at(const Segment &a, int i) {
    int j = a.rd + i;
    if (j >= a.cap)
      j -= a.cap;
    return slots[a.start + j];
  }
  int pop(Segment &a) {
    int y = at(a, 0);
    if (++a.rd == a.cap)
      a.rd = 0;
    --a.len;
    return y;
  }
  void push(Segment &a, int y) { at(a, a.len++) = y; }
  Layout(const Graph &g, Method m) : h(g.n) {
    if (m.policy != Static)
      c.resize(g.n);
    if (m.policy == Mark || m.policy == Lru)
      ts.resize(g.n);
    if (m.policy == Mark)
      epoch.resize(g.n);
    vector<int> tail = g.home;
    int threshold = ceil(sqrt(g.edges.size()));
    if (m.policy == Static && m.name != "static_degen") {
      auto key = [&](int u) {
        if (m.name == "prefix_freq_static")
          return g.train[u];
        if (m.name == "oracle_freq")
          return g.freq[u];
        if (m.name == "ivme_static")
          return int(g.deg[u] >= threshold);
        return g.deg[u];
      };
      for (size_t i = 0; i < tail.size(); ++i) {
        auto [u, v] = g.edges[i];
        if (key(u) != key(v))
          tail[i] = key(u) < key(v) ? u : v;
      }
    }
    for (int x : tail)
      ++h[x].cap;
    int size = 0;
    for (int i = 0; i < g.n; ++i) {
      h[i].start = size;
      size += h[i].cap;
      if (m.policy != Static) {
        c[i].start = size;
        c[i].cap =
            min(g.deg[i] - h[i].cap, m.policy == Unlimited ? INT_MAX : m.k);
        size += c[i].cap;
      }
    }
    slots.resize(size);
    for (size_t i = 0; i < tail.size(); ++i) {
      auto [x, y] = g.edges[i];
      push(h[tail[i]], x ^ y ^ tail[i]);
    }
  }
};
struct Stats {
  i64 home = 0, flush = 0, evict = 0, zero = 0;
  i64 inspections = 0; // Resident timestamps examined during victim choice.
  int live = 0;
  vector<int> trace;
  vector<i64> q;
};
struct Scalar {
  vector<i64> v, p;
  i64 q = 0, sum;
  explicit Scalar(int n) : v(n), p(n) {}
  void start(int x, int) { sum = p[x]; }
  void edge(int x, int y, bool flip) {
    sum += v[y];
    if (flip)
      p[y] -= v[x];
    else
      ++p[y];
  }
  void evict(int y, int z) {
    p[z] -= v[y];
    p[y] += v[z];
  }
  void finish(int x, bool flip) {
    if (flip)
      p[x] = sum;
    ++v[x];
    q += sum;
  }
};
// The hot loop is separately instantiated with all instrumentation removed.
// No parallel region. A vertex update consumes its old outgoing segments once.
template <Policy P, bool Check, bool Latency, class Payload>
[[gnu::noinline]] double execute(const Graph &g, Layout &l, Payload &payload,
                                 Stats &s) {
  constexpr bool dyn = P != Static;
  mt19937_64 rng(147081);
  auto live = [&](int x) {
    if constexpr (Check)
      s.live = max(s.live, l.h[x].len + (dyn ? l.c[x].len : 0));
  };
  if constexpr (Check) {
    for (int x = 0; x < g.n; ++x)
      live(x);
    s.trace.resize(g.seq.size());
    s.q.resize(g.seq.size());
  }
  if constexpr (Latency)
    s.trace.resize(g.seq.size());
  auto begin = Clock::now();
  for (int i = 0; i < int(g.seq.size()); ++i) {
    Clock::time_point t0;
    if constexpr (Latency)
      t0 = Clock::now();
    int x = g.seq[i];
    auto &h = l.h[x];
    int work = 0;
    if constexpr (Check) {
      s.home += h.len;
      work = h.len;
    }
    payload.start(x, i);
    if constexpr (P == Mark || P == Lru)
      l.ts[x] = i + 1;
    if constexpr (!dyn) {
      for (int j = h.start; j < h.start + h.len; ++j)
        payload.edge(x, l.slots[j], false);
    } else {
      auto &rev = l.c[x];
      if constexpr (Check) {
        s.flush += rev.len;
        work += rev.len;
      }
      while (rev.len) {
        int y = l.pop(rev);
        payload.edge(x, y, true);
        l.push(l.h[y], x);
        live(y);
      }
      while (h.len) {
        int y = l.pop(h);
        payload.edge(x, y, true);
        auto &r = l.c[y];
        if constexpr (P != Unlimited) {
          if (r.len == r.cap) {
            if constexpr (P == Lru) {
              // Oldest first, strict comparison keeps the FIFO winner on ties.
              int pick = 0, best = l.ts[l.at(r, 0)];
              for (int j = 1; j < r.len; ++j) {
                int stamp = l.ts[l.at(r, j)];
                if (stamp < best) {
                  pick = j;
                  best = stamp;
                }
              }
              if constexpr (Check)
                s.inspections += r.len;
              // Move the victim to the front without reordering survivors.
              int victim = l.at(r, pick);
              for (int j = pick; j > 0; --j)
                l.at(r, j) = l.at(r, j - 1);
              l.at(r, 0) = victim;
            } else if constexpr (P == Mark || P == Random) {
              int pick = 0;
              if constexpr (P == Mark) {
                // Uniform rank among unmarked residents. A new epoch starts
                // on the fault that finds all residents marked.
                int count = 0;
                for (int j = 0; j < r.len; ++j)
                  count += l.ts[l.at(r, j)] < l.epoch[y];
                if constexpr (Check)
                  s.inspections += r.len;
                if (!count) {
                  l.epoch[y] = i + 1;
                  pick = uniform_int_distribution<int>(0, r.len - 1)(rng);
                } else {
                  int k = uniform_int_distribution<int>(0, count - 1)(rng);
                  while (l.ts[l.at(r, pick)] >= l.epoch[y] || k-- > 0)
                    ++pick;
                  if constexpr (Check)
                    s.inspections += pick + 1; // Include the selected resident.
                }
              } else
                pick = uniform_int_distribution<int>(0, r.len - 1)(rng);
              swap(l.at(r, 0), l.at(r, pick));
            }
            int z = l.pop(r);
            payload.evict(y, z);
            l.push(l.h[z], y);
            live(z);
            if constexpr (Check) {
              ++s.evict;
              ++work;
            }
          }
        }
        l.push(r, x);
        live(y);
      }
    }
    payload.finish(x, dyn);
    if constexpr (Check) {
      s.trace[i] = work;
      s.q[i] = payload.q;
      s.zero += work == 0;
    }
    if constexpr (Latency)
      s.trace[i] =
          chrono::duration_cast<chrono::nanoseconds>(Clock::now() - t0).count();
  }
  return chrono::duration<double>(Clock::now() - begin).count();
}
template <bool Check = false, bool Latency = false, class Payload>
double replay(Policy p, const Graph &g, Layout &l, Payload &payload, Stats &s) {
#define CALL(mode)                                                             \
  case mode:                                                                   \
    return execute<mode, Check, Latency>(g, l, payload, s)
  switch (p) {
    CALL(Static);
    CALL(Unlimited);
    CALL(Fifo);
    CALL(Random);
    CALL(Mark);
    CALL(Lru);
  }
#undef CALL
  abort();
}
string tails(vector<int> &v) {
  sort(v.begin(), v.end());
  auto pct = [&](i64 k) { return v[(v.size() * k + 9999) / 10000 - 1]; };
  auto n = v.end() - upper_bound(v.begin(), v.end(), 1000);
  ostringstream o;
  o << pct(5000) << "," << pct(9900) << "," << pct(9990) << "," << pct(9999)
    << "," << v.back() << "," << n << "," << setprecision(15)
    << double(n) / v.size();
  return o.str();
}
