// rewrite/_nvcc_smoke.cu  — NVCC C++20 feature smoke test.
//
// Per DESIGN.md line 2777-2784: exercises every C++20 feature the
// library depends on at meaningful scale, so that if a future CUDA
// toolchain regresses on one of them, we catch it here before the
// whole framework breaks.
//
// NOT compiled by the normal `cargo build`. Run manually:
//
//   nvcc -ptx -arch=sm_89 -O3 -std=c++20 --expt-relaxed-constexpr \
//        --ftemplate-depth 4096 --ftemplate-backtrace-limit 50 \
//        -o /tmp/nvcc_smoke.ptx \
//        crates/gpu-search/src/rewrite/_nvcc_smoke.cu
//
// Or extended on CI. Compilation success is the pass criterion.

#include <cstddef>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <concepts>
#include <array>
#include <utility>

// ---------- String NTTPs (used by meta::Tag<"...">) ----------
namespace smoke {

template <size_t N>
struct StringLiteral {
    constexpr StringLiteral(const char (&s)[N]) {
        for (size_t i = 0; i < N; ++i) data[i] = s[i];
    }
    char data[N];
};

template <StringLiteral Name>
struct Tag {
    static constexpr auto name = Name.data;
};

using T1 = Tag<"mul_rat_rat">;
using T2 = Tag<"sub_ln_ln">;
using T3 = Tag<"recip_mul">;
static_assert(!std::is_same_v<T1, T2>);
static_assert(!std::is_same_v<T2, T3>);

// ---------- Consteval verification (used by canonical seed audits) ----------
consteval bool check_disc_range(uint8_t d) { return d < 12; }
static_assert(check_disc_range(0));
static_assert(check_disc_range(11));

// ---------- Concepts with lambdas (used by Visitor / DomainC) ----------
template <class T>
concept Incrementable = requires(T x) { ++x; };

template <class F, class Arg>
concept UnaryCallable = requires(F f, Arg a) { { f(a) } -> std::convertible_to<int>; };

constexpr auto check_unary = [](int x) { return x + 1; };
static_assert(UnaryCallable<decltype(check_unary), int>);

// ---------- Template-list metaprogramming up to a few hundred types ----------
template <size_t I> struct Marker {};

template <size_t... Is>
constexpr auto make_markers(std::index_sequence<Is...>) {
    return std::tuple<Marker<Is>...>{};
}

// 256-element tuple — stresses the ftemplate-depth / ftemplate-backtrace-limit.
using BigTuple = decltype(make_markers(std::make_index_sequence<256>{}));
static_assert(std::tuple_size_v<BigTuple> == 256);

// Recursive tuple_contains — stresses recursive instantiation.
template <class T, class Tuple> struct contains;
template <class T> struct contains<T, std::tuple<>> : std::false_type {};
template <class T, class Head, class... Rest>
struct contains<T, std::tuple<Head, Rest...>>
    : std::conditional_t<std::is_same_v<T, Head>,
        std::true_type,
        contains<T, std::tuple<Rest...>>> {};

static_assert( contains<Marker<42>,  BigTuple>::value);
static_assert(!contains<Marker<999>, BigTuple>::value);

// ---------- __host__ __device__ constexpr (used throughout) ----------
struct DualConstexpr {
    uint8_t value;
    __host__ __device__ constexpr DualConstexpr(uint8_t v) : value(v) {}
    __host__ __device__ constexpr bool operator==(DualConstexpr o) const {
        return value == o.value;
    }
};

static_assert(DualConstexpr{5} == DualConstexpr{5});
static_assert(!(DualConstexpr{5} == DualConstexpr{6}));

// ---------- Fold expressions (used by MatchExtractBindings) ----------
template <class... Ts>
constexpr size_t count_pack() { return sizeof...(Ts); }

static_assert(count_pack<int, char, double, long>() == 4);

// Fold with comma operator (used by fill_saved).
template <class... Ts>
constexpr std::array<int, sizeof...(Ts)> extract(Ts... ts) {
    std::array<int, sizeof...(Ts)> a{};
    size_t i = 0;
    ((a[i++] = ts), ...);
    return a;
}

constexpr auto a = extract(1, 2, 3, 4);
static_assert(a[0] == 1 && a[3] == 4);

// ---------- if constexpr (used widely) ----------
template <class T>
constexpr int classify() {
    if constexpr (std::is_integral_v<T>) return 1;
    else if constexpr (std::is_floating_point_v<T>) return 2;
    else return 0;
}
static_assert(classify<int>()    == 1);
static_assert(classify<double>() == 2);
static_assert(classify<void>()   == 0);

// ---------- std::conditional_t (used by ShapeOf_t) ----------
template <bool B, class T, class F>
using cond_t = std::conditional_t<B, T, F>;
static_assert(std::is_same_v<cond_t<true,  int, long>, int>);
static_assert(std::is_same_v<cond_t<false, int, long>, long>);

// ---------- Class template partial specialization with defaults ----------
// Mirrors plan::Stage's 6-param form (with default on last param).
template <class A, class B, class C, class D, class E, class F = std::tuple<>>
struct HexaTemplate {};

template <class A, class B, class C, class D, class E, class F>
struct HexaTemplate<A*, B, C, D, E, F> {  // specialization with pointer A
    using type = A;
};

using hex1 = HexaTemplate<int*, char, long, short, unsigned>;
static_assert(std::is_same_v<hex1::type, int>);

// ---------- Variable templates (used by is_binary_v, alg_index_v, etc.) ----------
template <class T> inline constexpr bool is_integer_v = std::is_integral_v<T>;
static_assert(is_integer_v<int>);
static_assert(!is_integer_v<double>);

}  // namespace smoke

// ---------- Global smoke: dummy kernel referencing the test types ----------
// Forces instantiation — if any piece above fails at instantiation, this
// fails to compile into PTX.
extern "C" __global__ void nvcc_smoke_kernel(uint8_t* out) {
    *out = smoke::classify<int>()
         + smoke::classify<double>()
         + (smoke::contains<smoke::Marker<0>, smoke::BigTuple>::value ? 1 : 0);
}
