"""
스트리밍 알고리즘 구현 및 정확도·메모리 트레이드오프 분석
- 데이터: Brown Corpus (NLTK 배포본, 약 100만 토큰) 를 한 토큰씩 스트림으로 처리
- 구현: Bloom Filter, Count-Min Sketch, HyperLogLog, Reservoir Sampling (모두 직접 구현)
- 실행: python streaming_algorithms.py
- 결과: results_stream/*.csv, figures_stream/*.png
"""
import os, io, sys, re, math, time, json, random, zipfile, hashlib, tracemalloc, urllib.request
from array import array
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED); np.random.seed(SEED)
os.makedirs("results_stream", exist_ok=True)
os.makedirs("figures_stream", exist_ok=True)
os.makedirs("data", exist_ok=True)

# ====================================================================== 데이터 준비 (STEP 01)
URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/brown.zip"
ZIP_PATH = "data/brown.zip"
if not os.path.exists(ZIP_PATH):
    print("downloading Brown corpus ...")
    urllib.request.urlretrieve(URL, ZIP_PATH)

ALNUM = re.compile(r"[A-Za-z0-9]")

def token_stream():
    """zip 안의 문서를 한 줄씩 읽어 단어(소문자) 토큰을 하나씩 yield. 전체를 메모리에 올리지 않는다."""
    with zipfile.ZipFile(ZIP_PATH) as z:
        names = sorted(n for n in z.namelist() if re.fullmatch(r"brown/c[a-z]\d\d", n))
        for name in names:
            with z.open(name) as f:
                for raw in io.TextIOWrapper(f, encoding="latin-1"):
                    for tok in raw.split():
                        word = tok.rsplit("/", 1)[0].lower()   # word/tag -> word
                        if ALNUM.search(word):                  # 구두점 토큰 제외
                            yield word

def bigram_stream():
    prev = None
    for w in token_stream():
        if prev is not None:
            yield prev + " " + w
        prev = w

# ====================================================================== 해시 유틸
def hash128(key, salt=b""):
    d = hashlib.blake2b(key.encode("utf-8"), digest_size=16, salt=salt).digest()
    return int.from_bytes(d[:8], "little"), int.from_bytes(d[8:], "little") | 1

def hash64(key, salt=b""):
    return int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8, salt=salt).digest(), "little")

# ====================================================================== 알고리즘 구현 (STEP 02)
class BloomFilter:
    """m 비트 배열 + k 개 해시. k 개 인덱스는 이중 해시(h1 + i*h2)로 생성 (Kirsch-Mitzenmacher)."""
    def __init__(self, m_bits, k):
        self.m, self.k = int(m_bits), int(k)
        self.bits = bytearray((self.m + 7) // 8)
    def _idx(self, h1, h2):
        m = self.m
        return [(h1 + i * h2) % m for i in range(self.k)]
    def add_hashed(self, h1, h2):
        bits = self.bits
        for p in self._idx(h1, h2):
            bits[p >> 3] |= 1 << (p & 7)
    def contains_hashed(self, h1, h2):
        bits = self.bits
        for p in self._idx(h1, h2):
            if not bits[p >> 3] & (1 << (p & 7)):
                return False
        return True
    def add(self, key):
        self.add_hashed(*hash128(key))
    def __contains__(self, key):
        return self.contains_hashed(*hash128(key))
    def nbytes(self):
        return len(self.bits)

class CountMinSketch:
    """depth x width 카운터 배열. 갱신은 모든 행 +count, 추정은 행별 값의 최솟값.
    conservative=True 이면 현재 추정값 + count 보다 작은 칸만 올리는 Conservative Update."""
    def __init__(self, width, depth, conservative=False):
        self.w, self.d, self.cons = int(width), int(depth), conservative
        self.table = [array("I", [0]) * self.w for _ in range(self.d)]
    def _cols(self, h1, h2):
        w = self.w
        return [(h1 + i * h2) % w for i in range(self.d)]
    def add_hashed(self, h1, h2, c=1):
        cols = self._cols(h1, h2)
        if self.cons:
            cur = min(self.table[i][j] for i, j in enumerate(cols))
            new = cur + c
            for i, j in enumerate(cols):
                if self.table[i][j] < new:
                    self.table[i][j] = new
        else:
            for i, j in enumerate(cols):
                self.table[i][j] += c
    def query_hashed(self, h1, h2):
        return min(self.table[i][j] for i, j in enumerate(self._cols(h1, h2)))
    def add(self, key, c=1):
        self.add_hashed(*hash128(key), c)
    def query(self, key):
        return self.query_hashed(*hash128(key))
    def nbytes(self):
        return self.w * self.d * 4

class HyperLogLog:
    """m = 2^p 개 레지스터. 64비트 해시의 상위 p 비트로 레지스터 선택, 나머지의 선행 0 개수+1 의 최댓값을 저장.
    추정: 조화평균 보정(alpha_m) + 소규모 구간 Linear Counting 보정."""
    def __init__(self, p):
        self.p, self.m = int(p), 1 << int(p)
        self.reg = bytearray(self.m)
        self.alpha = {16: 0.673, 32: 0.697, 64: 0.709}.get(self.m, 0.7213 / (1 + 1.079 / self.m))
    def add_hash(self, x):
        p = self.p
        idx = x >> (64 - p)
        rest = x & ((1 << (64 - p)) - 1)
        rho = (64 - p) - rest.bit_length() + 1
        if rho > self.reg[idx]:
            self.reg[idx] = rho
    def add(self, key, salt=b""):
        self.add_hash(hash64(key, salt))
    def estimate(self):
        m = self.m
        Z = sum(2.0 ** -r for r in self.reg)
        E = self.alpha * m * m / Z
        if E <= 2.5 * m:
            V = self.reg.count(0)
            if V:
                return m * math.log(m / V)
        return E
    def nbytes(self):
        return self.m

class ReservoirR:
    """Algorithm R: 처음 k 개 저장 후, i 번째 원소(i>k)는 확률 k/i 로 무작위 위치를 교체."""
    def __init__(self, k, seed=0):
        self.k, self.n, self.res = k, 0, []
        self.rng = random.Random(seed)
    def add(self, x):
        self.n += 1
        if len(self.res) < self.k:
            self.res.append(x)
        else:
            j = self.rng.randrange(self.n)
            if j < self.k:
                self.res[j] = x
    def nbytes(self):
        return sys.getsizeof(self.res)

class ReservoirL:
    """Algorithm L (확장 기법): 난수 호출 대신 '건너뛸 개수'를 한 번에 계산해 처리 속도를 높인다."""
    def __init__(self, k, seed=0):
        self.k, self.n, self.res = k, 0, []
        self.rng = random.Random(seed)
        self.W = None
        self.next_i = None
    def _skip(self):
        r = self.rng
        self.W *= math.exp(math.log(r.random()) / self.k)
        self.next_i += int(math.log(r.random()) / math.log(1 - self.W)) + 1
    def add(self, x):
        self.n += 1
        if len(self.res) < self.k:
            self.res.append(x)
            if len(self.res) == self.k:
                self.W = math.exp(math.log(self.rng.random()) / self.k)
                self.next_i = self.k
                self._skip()
        elif self.n == self.next_i:
            self.res[self.rng.randrange(self.k)] = x
            self._skip()
    def nbytes(self):
        return sys.getsizeof(self.res)

# ====================================================================== 측정 유틸
def timed(fn):
    t = time.perf_counter(); out = fn(); return out, time.perf_counter() - t

def peak_mem(fn):
    tracemalloc.start()
    tracemalloc.reset_peak()
    fn()
    cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak

# ====================================================================== STEP 03 Ground Truth (정확한 계산)
print("== ground truth ==")
def gt_build():
    freq = Counter()
    n = 0
    for w in token_stream():
        freq[w] += 1; n += 1
    return freq, n
(freq, N), t_gt_cnt = timed(gt_build)
print("tokens N =", N, " distinct words =", len(freq), f" ({t_gt_cnt:.1f}s)")

def gt_bigram():
    first, second = set(), set()
    half = N // 2
    i = 0
    prev = None
    for w in token_stream():
        if prev is not None:
            b = prev + " " + w
            (first if i < half else second).add(b)
            i += 1
        prev = w
    return first, second
(bi_first, bi_second), _ = timed(gt_bigram)
bi_all = bi_first | bi_second
neg_keys = sorted(bi_second - bi_first)       # 첫 절반에 없었던(실제 미포함) 질의 키
pos_keys = sorted(bi_first)
print("bigrams: first-half distinct =", len(bi_first), " all distinct =", len(bi_all), " negative queries =", len(neg_keys))
D_WORDS, D_BIGRAMS = len(freq), len(bi_all)
HALF = N // 2

info = {"N_tokens": N, "distinct_words": D_WORDS, "distinct_bigrams": D_BIGRAMS,
        "bloom_inserted_distinct": len(bi_first), "bloom_negative_queries": len(neg_keys)}
top_words = [w for w, _ in freq.most_common(100)]
hapax = [w for w, c in freq.items() if c == 1]
info["hapax_words"] = len(hapax)
info["top100_share"] = sum(freq[w] for w in top_words) / N
info["top10"] = freq.most_common(10)
print(info)

# ====================================================================== 메인 실험 설정
MAIN = {"bloom_bits_per_elem": 10, "bloom_k": 7, "cms_w": 5000, "cms_d": 5, "hll_p": 12, "res_k": 1000}
bloom_m = MAIN["bloom_bits_per_elem"] * len(bi_first)
rows_main = []

# ---------------------------------------------------------------- Bloom Filter (메인)
def run_bloom(bf):
    i = 0
    prev = None
    for w in token_stream():
        if prev is not None:
            if i >= HALF:
                break
            bf.add(prev + " " + w)
            i += 1
        prev = w
    return bf
bf, t_ins = timed(lambda: run_bloom(BloomFilter(bloom_m, MAIN["bloom_k"])))
fn = sum(1 for key in pos_keys if key not in bf)
t0 = time.perf_counter()
fp = sum(1 for key in neg_keys if key in bf)
t_q = time.perf_counter() - t0
fpr = fp / len(neg_keys)
theory = (1 - math.exp(-MAIN["bloom_k"] * len(bi_first) / bloom_m)) ** MAIN["bloom_k"]
mem_bf = peak_mem(lambda: run_bloom(BloomFilter(bloom_m, MAIN["bloom_k"])))
def exact_set_build():
    s = set(); i = 0; prev = None
    for w in token_stream():
        if prev is not None:
            if i >= HALF: break
            s.add(prev + " " + w); i += 1
        prev = w
    return s
_, t_set = timed(exact_set_build)
mem_set = peak_mem(exact_set_build)
ex_set = exact_set_build()
t0 = time.perf_counter(); _ = sum(1 for key in neg_keys if key in ex_set); t_set_q = time.perf_counter() - t0
_, t_read = timed(lambda: sum(1 for _ in token_stream()))
rows_main.append({"algo": "(기준) 스트림 읽기만", "metric": "-", "value": np.nan, "time_build_s": t_read, "throughput_build": N / t_read})
rows_main.append({"algo": "Bloom Filter", "metric": "FPR", "value": fpr, "theory": theory, "false_negative": fn,
                  "struct_bytes": bf.nbytes(), "peak_bytes": mem_bf, "exact_peak_bytes": mem_set,
                  "time_build_s": t_ins, "throughput_build": HALF / t_ins,
                  "time_query_s": t_q, "throughput_query": len(neg_keys) / t_q,
                  "exact_time_build_s": t_set, "exact_throughput_build": HALF / t_set, "exact_throughput_query": len(neg_keys) / t_set_q})
print("Bloom:", rows_main[-1])
del ex_set

# ---------------------------------------------------------------- Count-Min Sketch (메인)
def run_cms(cms):
    for w in token_stream():
        cms.add(w)
    return cms
cms, t_cms = timed(lambda: run_cms(CountMinSketch(MAIN["cms_w"], MAIN["cms_d"])))
cms_c, t_cms_c = timed(lambda: run_cms(CountMinSketch(MAIN["cms_w"], MAIN["cms_d"], conservative=True)))
mem_cms = peak_mem(lambda: run_cms(CountMinSketch(MAIN["cms_w"], MAIN["cms_d"])))
def exact_counter():
    c = Counter()
    for w in token_stream():
        c[w] += 1
    return c
_, t_cnt = timed(exact_counter)
mem_cnt = peak_mem(exact_counter)

def cms_eval(sk, name):
    est = {w: sk.query(w) for w in freq}
    rel = np.array([(est[w] - freq[w]) / freq[w] for w in freq])
    under = int(sum(1 for w in freq if est[w] < freq[w]))
    eps = math.e / sk.w
    viol = sum(1 for w in freq if est[w] - freq[w] > eps * N) / len(freq)
    top_rel = np.mean([(est[w] - freq[w]) / freq[w] for w in top_words])
    hap_rel = np.mean([(est[w] - freq[w]) / freq[w] for w in hapax])
    return {"mean_rel_err_all": float(rel.mean()), "median_rel_err_all": float(np.median(rel)),
            "mean_rel_err_top100": float(top_rel), "mean_rel_err_hapax": float(hap_rel),
            "max_abs_err": int(max(est[w] - freq[w] for w in freq)),
            "underestimates": under, "eps_N": eps * N, "viol_rate": viol}
ev, ev_c = cms_eval(cms, "CMS"), cms_eval(cms_c, "CMS-CU")
rows_main.append({"algo": "Count-Min Sketch", "metric": "mean_rel_err_all", "value": ev["mean_rel_err_all"],
                  "struct_bytes": cms.nbytes(), "peak_bytes": mem_cms, "exact_peak_bytes": mem_cnt,
                  "time_build_s": t_cms, "throughput_build": N / t_cms, "exact_time_build_s": t_cnt, **{"cms_" + k: v for k, v in ev.items()}})
rows_main.append({"algo": "Count-Min Sketch (Conservative Update)", "metric": "mean_rel_err_all", "value": ev_c["mean_rel_err_all"],
                  "struct_bytes": cms_c.nbytes(), "time_build_s": t_cms_c, "throughput_build": N / t_cms_c,
                  **{"cms_" + k: v for k, v in ev_c.items()}})
print("CMS:", ev, "\nCMS-CU:", ev_c)

# ---------------------------------------------------------------- HyperLogLog (메인)
def run_hll(h_w, h_b):
    for w in token_stream():
        h_w.add(w)
    return h_w
def run_hll_bigram(h):
    for b in bigram_stream():
        h.add(b)
    return h
hw, t_hw = timed(lambda: run_hll(HyperLogLog(MAIN["hll_p"]), None))
hb, t_hb = timed(lambda: run_hll_bigram(HyperLogLog(MAIN["hll_p"])))
mem_hll = peak_mem(lambda: run_hll_bigram(HyperLogLog(MAIN["hll_p"])))
def exact_bigram_set():
    return set(bigram_stream())
_, t_ebs = timed(exact_bigram_set)
mem_ebs = peak_mem(exact_bigram_set)
est_w, est_b = hw.estimate(), hb.estimate()
rows_main.append({"algo": "HyperLogLog (단어)", "metric": "rel_err", "value": abs(est_w - D_WORDS) / D_WORDS,
                  "estimate": est_w, "truth": D_WORDS, "struct_bytes": hw.nbytes(),
                  "time_build_s": t_hw, "throughput_build": N / t_hw,
                  "theory": 1.04 / math.sqrt(hw.m)})
rows_main.append({"algo": "HyperLogLog (바이그램)", "metric": "rel_err", "value": abs(est_b - D_BIGRAMS) / D_BIGRAMS,
                  "estimate": est_b, "truth": D_BIGRAMS, "struct_bytes": hb.nbytes(), "peak_bytes": mem_hll,
                  "exact_peak_bytes": mem_ebs, "time_build_s": t_hb, "throughput_build": N / t_hb,
                  "exact_time_build_s": t_ebs, "theory": 1.04 / math.sqrt(hb.m)})
print("HLL:", est_w, D_WORDS, est_b, D_BIGRAMS)

# ---------------------------------------------------------------- Reservoir Sampling (메인)
true_mean_len = sum(len(w) * c for w, c in freq.items()) / N
true_top20 = {w: freq[w] / N for w, _ in freq.most_common(20)}
def run_res(cls, k, seed):
    r = cls(k, seed)
    for w in token_stream():
        r.add(w)
    return r
rR, t_rR = timed(lambda: run_res(ReservoirR, MAIN["res_k"], SEED))
rL, t_rL = timed(lambda: run_res(ReservoirL, MAIN["res_k"], SEED))
mem_res = peak_mem(lambda: run_res(ReservoirR, MAIN["res_k"], SEED))

def res_metrics(sample, k):
    c = Counter(sample)
    top_err = np.mean([abs(c[w] / k - p) / p for w, p in true_top20.items()])
    mean_len = sum(len(w) for w in sample) / k
    return top_err, abs(mean_len - true_mean_len) / true_mean_len

for name, r, t in [("Reservoir Sampling (Algorithm R)", rR, t_rR), ("Reservoir Sampling (Algorithm L)", rL, t_rL)]:
    te, le = res_metrics(r.res, MAIN["res_k"])
    rows_main.append({"algo": name, "metric": "top20_rel_err", "value": te, "mean_len_rel_err": le,
                      "struct_bytes": r.nbytes(), "peak_bytes": mem_res if "R)" in name else np.nan,
                      "time_build_s": t, "throughput_build": N / t})
print("Reservoir done")

main_df = pd.DataFrame(rows_main)
main_df.to_csv("results_stream/main_results.csv", index=False)
json.dump(info, open("results_stream/dataset_info.json", "w"), ensure_ascii=False, indent=2, default=str)
print(main_df.T.to_string())

# ====================================================================== 파라미터 비교 (선택 +3점)
# Bloom / HLL 은 멱등(같은 원소를 여러 번 넣어도 상태 동일), CMS 는 덧셈이 교환 가능하므로
# 스트림을 고유 원소(+횟수)로 압축해 처리해도 결과 상태는 스트림을 그대로 넣은 것과 완전히 같다.
print("== sweeps ==")
H_pos = [hash128(k) for k in pos_keys]
H_neg = [hash128(k) for k in neg_keys]

# ---- Bloom
bl_rows = []
n_ins = len(pos_keys)
for bpe in [2, 4, 8, 12, 16]:
    for k in [1, 2, 4, 6, 8, 11]:
        bf_ = BloomFilter(bpe * n_ins, k)
        for h1, h2 in H_pos:
            bf_.add_hashed(h1, h2)
        fp_ = sum(1 for h1, h2 in H_neg if bf_.contains_hashed(h1, h2))
        th = (1 - math.exp(-k * n_ins / (bpe * n_ins))) ** k
        bl_rows.append({"bits_per_elem": bpe, "k": k, "memory_KB": bf_.nbytes() / 1024,
                        "FPR": fp_ / len(H_neg), "theory_FPR": th})
bl_df = pd.DataFrame(bl_rows); bl_df.to_csv("results_stream/sweep_bloom.csv", index=False)
print(bl_df.pivot(index="bits_per_elem", columns="k", values="FPR").round(4))

# ---- CMS
H_words = {w: hash128(w) for w in freq}
cms_rows = []
for width in [500, 1000, 2000, 5000, 10000, 20000, 50000]:
    for depth in [1, 2, 3, 5, 8]:
        sk = CountMinSketch(width, depth)
        for w, c in freq.items():
            sk.add_hashed(*H_words[w], c)
        est = {w: sk.query_hashed(*H_words[w]) for w in freq}
        rel_all = np.mean([(est[w] - freq[w]) / freq[w] for w in freq])
        rel_top = np.mean([(est[w] - freq[w]) / freq[w] for w in top_words])
        rel_hap = np.mean([(est[w] - freq[w]) / freq[w] for w in hapax])
        cms_rows.append({"width": width, "depth": depth, "memory_KB": sk.nbytes() / 1024,
                         "mean_rel_err_all": rel_all, "mean_rel_err_top100": rel_top,
                         "mean_rel_err_hapax": rel_hap,
                         "max_abs_err": max(est[w] - freq[w] for w in freq)})
cms_df = pd.DataFrame(cms_rows); cms_df.to_csv("results_stream/sweep_cms.csv", index=False)
print(cms_df.pivot(index="width", columns="depth", values="mean_rel_err_all").round(3))

# ---- HLL (서로 다른 해시 salt 8 개로 반복, 평균 상대오차)
salts = [bytes([i + 1]) * 4 for i in range(8)]
all_bigrams = list(bi_all)
hll_rows = []
hashes_per_salt = [[hash64(b, s) for b in all_bigrams] for s in salts]
for p in [4, 6, 8, 10, 12, 14]:
    errs = []
    for hs in hashes_per_salt:
        h = HyperLogLog(p)
        for x in hs:
            h.add_hash(x)
        errs.append(abs(h.estimate() - D_BIGRAMS) / D_BIGRAMS)
    hll_rows.append({"p": p, "registers": 1 << p, "memory_bytes": 1 << p,
                     "mean_rel_err": float(np.mean(errs)), "max_rel_err": float(np.max(errs)),
                     "theory_std_err": 1.04 / math.sqrt(1 << p)})
hll_df = pd.DataFrame(hll_rows); hll_df.to_csv("results_stream/sweep_hll.csv", index=False)
print(hll_df.round(4))

# ---- Reservoir (Algorithm L, 20 회 반복) + 균등성 검정(Algorithm R)
res_rows = []
words_list = None
def stream_list():
    return list(token_stream())
words_list = stream_list()     # 파라미터 반복 실험 속도를 위해 한 번 캐시(알고리즘은 한 원소씩 처리)
for k in [100, 500, 1000, 5000, 10000, 50000]:
    te_l, le_l = [], []
    for t in range(20):
        r = ReservoirL(k, seed=1000 + t)
        for w in words_list:
            r.add(w)
        te, le = res_metrics(r.res, k)
        te_l.append(te); le_l.append(le)
    res_rows.append({"k": k, "memory_KB": sys.getsizeof(r.res) / 1024,
                     "top20_rel_err": float(np.mean(te_l)), "mean_len_rel_err": float(np.mean(le_l))})
res_df = pd.DataFrame(res_rows); res_df.to_csv("results_stream/sweep_reservoir.csv", index=False)
print(res_df.round(4))

def uniformity(cls, k=1000, trials=30):
    deciles = np.zeros(10)
    for t in range(trials):
        r = cls(k, seed=5000 + t)
        for i in range(N):
            r.add(i)
        for idx in r.res:
            deciles[min(9, idx * 10 // N)] += 1
    exp = trials * k / 10
    chi2 = float(((deciles - exp) ** 2 / exp).sum())
    return deciles.tolist(), chi2
dec_r, chi_r = uniformity(ReservoirR)
dec_l, chi_l = uniformity(ReservoirL)
uni = {"R": {"decile_counts": dec_r, "chi2": chi_r}, "L": {"decile_counts": dec_l, "chi2": chi_l},
       "chi2_crit_df9_p05": 16.919}
json.dump(uni, open("results_stream/uniformity.json", "w"), indent=2)
print("uniformity", uni)

# ====================================================================== 그림
fig, ax = plt.subplots(2, 2, figsize=(12, 9))
for bpe, g in bl_df.groupby("bits_per_elem"):
    ax[0, 0].plot(g["k"], g["FPR"], marker="o", label=f"{bpe} bits/elem")
ax[0, 0].set_yscale("log"); ax[0, 0].set_xlabel("k (hash functions)"); ax[0, 0].set_ylabel("FPR"); ax[0, 0].set_title("Bloom Filter"); ax[0, 0].legend()
for d, g in cms_df.groupby("depth"):
    ax[0, 1].plot(g["memory_KB"], g["mean_rel_err_all"], marker="o", label=f"depth={d}")
ax[0, 1].set_xscale("log"); ax[0, 1].set_yscale("log"); ax[0, 1].set_xlabel("memory (KB)"); ax[0, 1].set_ylabel("mean relative error (all words)"); ax[0, 1].set_title("Count-Min Sketch"); ax[0, 1].legend()
ax[1, 0].errorbar(hll_df["registers"], hll_df["mean_rel_err"], fmt="o-", label="measured (mean of 8 salts)")
ax[1, 0].plot(hll_df["registers"], hll_df["theory_std_err"], "k--", label="1.04/sqrt(m)")
ax[1, 0].set_xscale("log", base=2); ax[1, 0].set_yscale("log"); ax[1, 0].set_xlabel("registers m"); ax[1, 0].set_ylabel("relative error"); ax[1, 0].set_title("HyperLogLog"); ax[1, 0].legend()
ax[1, 1].plot(res_df["k"], res_df["top20_rel_err"], "o-", label="top-20 word freq")
ax[1, 1].plot(res_df["k"], res_df["mean_len_rel_err"], "s-", label="mean word length")
ax[1, 1].set_xscale("log"); ax[1, 1].set_yscale("log"); ax[1, 1].set_xlabel("sample size k"); ax[1, 1].set_ylabel("relative error"); ax[1, 1].set_title("Reservoir Sampling"); ax[1, 1].legend()
plt.tight_layout(); plt.savefig("figures_stream/01_parameter_sweeps.png", dpi=120); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
g = cms_df[cms_df.depth == 5]
ax[0].plot(g["width"], g["mean_rel_err_top100"], "o-", label="top-100 words")
ax[0].plot(g["width"], g["mean_rel_err_all"], "s-", label="all words")
ax[0].plot(g["width"], g["mean_rel_err_hapax"], "^-", label="words seen once")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("width (depth=5)"); ax[0].set_ylabel("mean relative error"); ax[0].set_title("CMS error by word frequency"); ax[0].legend()
ax[1].bar(range(10), dec_r, label="Algorithm R", alpha=.7); ax[1].plot(range(10), dec_l, "ro-", label="Algorithm L")
ax[1].axhline(30 * 1000 / 10, color="k", ls="--"); ax[1].set_xlabel("stream position decile"); ax[1].set_ylabel("times sampled (30 trials)"); ax[1].set_title("Reservoir uniformity"); ax[1].legend()
plt.tight_layout(); plt.savefig("figures_stream/02_cms_error_and_uniformity.png", dpi=120); plt.close()
print("DONE")
