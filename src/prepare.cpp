#include "graph.hpp"
struct Row {
  int a, b, t;
};
int main(int argc, char **argv) {
  assert(argc == 4);
  auto begin = Clock::now();
  ios::sync_with_stdio(false);
  cin.tie(nullptr);
  vector<Row> rows;
  Row e;
  if (string(argv[1]) == "stackoverflow") {
    rows.resize(10000000);
    cin.read((char *)rows.data(), rows.size() * sizeof(Row));
    assert(cin && cin.peek() == EOF);
  } else
    while (cin >> e.a >> e.b >> e.t)
      rows.push_back(e);
  assert(cin.eof() && rows.size() > 100);
  bool ordered = is_sorted(rows.begin(), rows.end(),
                           [](Row a, Row b) { return a.t < b.t; });
  if (!ordered)
    stable_sort(rows.begin(), rows.end(),
                [](Row a, Row b) { return a.t < b.t; });
  size_t full = rows.size(), limit = stoull(argv[3]) + size_t(0);
  if (limit) {
    assert(full >= limit);
    rows.resize(limit);
  }
  Graph g;
  vector<int> ids;
  for (auto r : rows) {
    ids.push_back(2 * r.a);
    ids.push_back(2 * r.b + 1);
  }
  sort(ids.begin(), ids.end());
  ids.erase(unique(ids.begin(), ids.end()), ids.end());
  g.n = ids.size();
  g.train.resize(g.n);
  unordered_map<int, int> mp;
  mp.reserve(g.n);
  for (int i = 0; i < g.n; i++)
    mp[ids[i]] = i;
  int cut = rows.size() / 2;
  for (int i = 0; i < (int)rows.size(); i++) {
    auto [a, b, t] = rows[i];
    int x = mp.at(2 * a), y = mp.at(2 * b + 1);
    if (i < cut) {
      g.edges.push_back({x, y});
      ++g.train[x];
      ++g.train[y];
    } else {
      g.seq.push_back(x);
      g.seq.push_back(y);
    }
  }
  mp.clear();
  auto &v = g.edges;
  sort(v.begin(), v.end(),
       [](Edge x, Edge y) { return tie(x.a, x.b) < tie(y.a, y.b); });
  v.erase(unique(v.begin(), v.end(),
                 [](Edge x, Edge y) { return x.a == y.a && x.b == y.b; }),
          v.end());
  g.prepare();
  g.file(argv[2], false);
  cout << argv[1] << "," << full << "," << ordered << "," << rows.size() << ","
       << cut << "," << rows[cut].t << "," << rows.back().t << "," << g.n << ","
       << v.size() << "," << g.alpha << "," << g.seq.size() << ","
       << *max_element(g.deg.begin(), g.deg.end()) << ","
       << chrono::duration<double>(Clock::now() - begin).count() << "\n";
}
