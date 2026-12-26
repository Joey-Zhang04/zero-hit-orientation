#pragma once
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <random>
#include <vector>
namespace hf {
using I = std::int64_t;
enum class Rule { fifo, random, mark };
struct Audit {
  I reads = 0, incoming = 0, hits = 0, hit_reads = 0, steps = 0, miss = 0,
    flush = 0, evict = 0;
  int peak_m1 = 0, peak_m2 = 0;
};
// External handles are valid only through deletion. The graph owns all records.
// Link reads load a complete snapshot through load(), including in the checker.
// Hit flags and operation counts are observer state, invisible to the policy.
class Engine {
public:
  struct EdgeRec;
  using Handle = EdgeRec *;

private:
  struct Fields {
    int u, v;
    I w;
    uint64_t token;
    bool reverse;
    Handle prev, next;
  };

public:
  struct EdgeRec {
  private:
    friend class Engine;
    Fields f;
  };

private:
  struct List {
    Handle head = nullptr, tail = nullptr;
    int n = 0;
  };
  struct Vertex {
    List h, c;
    I val = 0, sigma = 0;
    int homes = 0;
    uint64_t ts = 0, epoch = 0;
  };
  std::vector<Vertex> nodes;
  int k;
  Rule rule;
  std::mt19937_64 rng;
  uint64_t serial = 0;
  int actor = -1;
  size_t allocated = 0;
  Audit &audit;
  Fields load(Handle e) {
    Fields a = e->f;
    if (actor >= 0) {
      ++audit.reads;
      if ((a.reverse ? a.u : a.v) == actor)
        ++audit.incoming;
    }
    return a;
  }
  void append(List &l, Handle e, bool rev) {
    e->f.reverse = rev;
    e->f.prev = l.tail;
    e->f.next = nullptr;
    if (l.tail)
      l.tail->f.next = e;
    else
      l.head = e;
    l.tail = e;
    ++l.n;
  }
  void unlink(List &l, Fields a) {
    if (a.prev)
      a.prev->f.next = a.next;
    else
      l.head = a.next;
    if (a.next)
      a.next->f.prev = a.prev;
    else
      l.tail = a.prev;
    --l.n;
  }
  List &owner(Fields a) { return a.reverse ? nodes[a.v].c : nodes[a.u].h; }
  void flip(Handle e, Fields a) {
    auto &x = nodes[a.reverse ? a.v : a.u];
    auto &y = nodes[a.reverse ? a.u : a.v];
    y.sigma -= a.w * x.val;
    x.sigma += a.w * y.val;
    unlink(owner(a), a);
    append(a.reverse ? y.h : y.c, e, !a.reverse);
  }
  Handle victim(Vertex &v, uint64_t t) {
    if (rule == Rule::fifo)
      return v.c.head;
    // Reservoir sample among unmarked residents. Restart only when necessary.
    int count = 0;
    Handle chosen = nullptr;
    for (auto e = v.c.head; e;) {
      auto a = load(e);
      if (rule == Rule::random || nodes[a.u].ts < v.epoch) {
        if (std::uniform_int_distribution<int>(1, ++count)(rng) == 1)
          chosen = e;
      }
      e = a.next;
    }
    if (chosen)
      return chosen;
    v.epoch = t;
    int j = std::uniform_int_distribution<int>(0, k - 1)(rng);
    auto e = v.c.head;
    while (j--)
      e = load(e).next;
    return e;
  }

public:
  I q = 0;
  Engine(int n, int cap, Rule r, Audit &obs, uint64_t seed = 147081)
      : nodes(n), k(cap), rule(r), rng(seed), audit(obs) {
    assert(k > 0);
  }
  Engine(const Engine &) = delete;
  Engine &operator=(const Engine &) = delete;
  ~Engine() {
    for (auto &v : nodes)
      for (auto l : {v.h, v.c})
        while (l.head) {
          auto e = l.head;
          l.head = load(e).next;
          delete e;
        }
  }
  size_t bytes() const {
    return sizeof(*this) + sizeof(Vertex) * nodes.capacity() +
           allocated * sizeof(EdgeRec);
  }
  size_t records() const { return allocated; }
  int degree(int x) const { return nodes[x].h.n + nodes[x].c.n; }
  int reverse_count(int x) const { return nodes[x].c.n; }
  int homes(int x) const { return nodes[x].homes; }
  I value(int x) const { return nodes[x].val; }
  I sigma(int x) const { return nodes[x].sigma; }
  auto inspect(Handle e) { return load(e); }
  Handle insert(int u, int v, I w) {
    auto e = new EdgeRec;
    ++allocated;
    e->f = {u, v, w, ++serial, false, nullptr, nullptr};
    append(nodes[u].h, e, false);
    ++nodes[u].homes;
    nodes[v].sigma += w * nodes[u].val;
    q += w * nodes[u].val * nodes[v].val;
    return e;
  }
  void erase(Handle e) {
    auto a = load(e);
    unlink(owner(a), a);
    nodes[a.reverse ? a.u : a.v].sigma -=
        a.w * nodes[a.reverse ? a.v : a.u].val;
    q -= a.w * nodes[a.u].val * nodes[a.v].val;
    --nodes[a.u].homes;
    delete e;
    --allocated;
  }
  // Normalize to the new home atomically. A reverse resident already has
  // the desired direction. Neither case needs room in any reverse queue.
  void switch_home(Handle e) {
    auto a = load(e);
    unlink(owner(a), a);
    auto &x = nodes[a.u];
    auto &y = nodes[a.v];
    if (!a.reverse) {
      y.sigma -= a.w * x.val;
      x.sigma += a.w * y.val;
    }
    --x.homes;
    ++y.homes;
    e->f.u = a.v;
    e->f.v = a.u;
    append(y.h, e, false);
  }
  void update(int x, I delta, uint64_t t = 0) {
    auto &a = nodes[x];
    int h = a.h.n, f = a.c.n, b = 0;
    auto before = audit.reads;
    actor = x;
    if (rule == Rule::mark) {
      assert(t > a.ts);
      a.ts = t;
    }
    // All partial sums use pre-update values. Each outgoing edge flips,
    // so the final incoming sum is exactly the full weighted neighborhood.
    while (a.c.head) {
      auto e = a.c.head;
      flip(e, load(e));
    }
    while (a.h.head) {
      auto e = a.h.head;
      auto edge = load(e);
      auto &v = nodes[edge.v];
      if (v.c.n == k) {
        auto z = victim(v, t);
        flip(z, load(z));
        ++b;
        assert(v.c.n == k - 1);
      }
      flip(e, edge);
    }
    q += delta * a.sigma;
    a.val += delta;
    actor = -1;
    if (h + f == 0) {
      ++audit.hits;
      audit.hit_reads += audit.reads - before;
      assert(before == audit.reads);
    }
    assert(!audit.incoming && b <= h && h <= a.homes && f <= k);
    ++audit.steps;
    audit.miss += h;
    audit.flush += f;
    audit.evict += b;
    audit.peak_m1 = std::max(audit.peak_m1, h + f + b);
    audit.peak_m2 = std::max(audit.peak_m2, 2 * (h + f) + b);
  }
  template <class Visit> void walk(Visit visit) {
    size_t seen = 0;
    for (int x = 0; x < int(nodes.size()); ++x)
      for (bool rev : {false, true}) {
        auto &l = rev ? nodes[x].c : nodes[x].h;
        Handle prev = nullptr;
        int count = 0;
        for (auto e = l.head; e;) {
          auto a = load(e);
          assert(a.prev == prev && a.reverse == rev && (rev ? a.v : a.u) == x);
          ++count;
          ++seen;
          assert(seen <= allocated);
          visit(e, a);
          prev = e;
          e = a.next;
        }
        assert(count == l.n && prev == l.tail && (!rev || count <= k));
      }
    assert(seen == allocated);
  }
};
} // namespace hf
