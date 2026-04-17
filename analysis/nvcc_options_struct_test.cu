#include <cstdint>
#include <type_traits>

template <class... Ts>
struct TypeList {};

template <class K, class List>
struct IndexOf;

template <class K, class... Tail>
struct IndexOf<K, TypeList<K, Tail...>> : std::integral_constant<uint8_t, 0> {};

template <class K, class Head, class... Tail>
struct IndexOf<K, TypeList<Head, Tail...>>
    : std::integral_constant<uint8_t, static_cast<uint8_t>(1 + IndexOf<K, TypeList<Tail...>>::value)> {};

template <class K, class List>
inline constexpr uint8_t index_of_v = IndexOf<K, List>::value;

struct nullary_t {};
struct unary_t {};
struct binary_t {};

struct finite_t {};
struct nonfinite_t {};

struct singleton_t {};
struct nonsingleton_t {};

struct commutative_t {};
struct noncommutative_t {};

struct UnaryPayload {
    uint8_t child;
};

struct BinaryPayload {
    uint8_t lhs;
    uint8_t rhs;
};

template <
    class Arity_,
    class Finiteness_,
    class Singleton_,
    class Commutativity_,
    uint8_t Capacity_
>
struct KindOptions {
    using arity = Arity_;
    using finiteness = Finiteness_;
    using singleton = Singleton_;
    using commutativity = Commutativity_;
    static constexpr uint8_t capacity = Capacity_;
};

template <class Payload_, class Opts>
struct KindBase {
    using payload = Payload_;
    using arity = typename Opts::arity;
    using finiteness = typename Opts::finiteness;
    using singleton = typename Opts::singleton;
    using commutativity = typename Opts::commutativity;

    static constexpr uint8_t capacity = Opts::capacity;

    static constexpr bool is_unary =
        std::is_same_v<arity, unary_t>;
    static constexpr bool is_binary =
        std::is_same_v<arity, binary_t>;
    static constexpr bool is_finite =
        std::is_same_v<finiteness, finite_t>;
    static constexpr bool is_singleton =
        std::is_same_v<singleton, singleton_t>;
    static constexpr bool is_commutative =
        std::is_same_v<commutativity, commutative_t>;
};

using singleton_nonfinite =
    KindOptions<nullary_t, nonfinite_t, singleton_t, noncommutative_t, 1>;

using singleton_finite =
    KindOptions<nullary_t, finite_t, singleton_t, noncommutative_t, 1>;

using finite_value =
    KindOptions<nullary_t, finite_t, nonsingleton_t, noncommutative_t, 32>;

using finite_unary =
    KindOptions<unary_t, finite_t, nonsingleton_t, noncommutative_t, 32>;

using finite_binary =
    KindOptions<binary_t, finite_t, nonsingleton_t, noncommutative_t, 32>;

using finite_binary_commutative =
    KindOptions<binary_t, finite_t, nonsingleton_t, commutative_t, 32>;

struct Undef  : KindBase<void, singleton_nonfinite> {};
struct NegInf : KindBase<void, singleton_nonfinite> {};
struct PosInf : KindBase<void, singleton_nonfinite> {};
struct Var0   : KindBase<void, singleton_finite> {};
struct Var1   : KindBase<void, singleton_finite> {};
struct Rat    : KindBase<int8_t, finite_value> {};
struct Exp    : KindBase<UnaryPayload, finite_unary> {};
struct Ln     : KindBase<UnaryPayload, finite_unary> {};
struct Recip  : KindBase<UnaryPayload, finite_unary> {};
struct Sub    : KindBase<BinaryPayload, finite_binary> {};
struct Add    : KindBase<BinaryPayload, finite_binary_commutative> {};
struct Mul    : KindBase<BinaryPayload, finite_binary_commutative> {};

using AllKinds = TypeList<Undef, NegInf, PosInf, Var0, Var1, Rat, Exp, Ln, Recip, Sub, Add, Mul>;

template <class K>
struct KindTraits : K {
    static constexpr uint8_t disc = index_of_v<K, AllKinds>;
};

static_assert(KindTraits<Undef>::disc == 0);
static_assert(KindTraits<Var0>::disc == 3);
static_assert(KindTraits<Rat>::disc == 5);
static_assert(KindTraits<Add>::disc == 10);
static_assert(KindTraits<Mul>::disc == 11);

static_assert(KindTraits<Undef>::is_singleton);
static_assert(!KindTraits<Undef>::is_finite);
static_assert(KindTraits<Var0>::is_singleton);
static_assert(KindTraits<Var0>::is_finite);
static_assert(KindTraits<Rat>::capacity == 32);
static_assert(KindTraits<Exp>::is_unary);
static_assert(!KindTraits<Exp>::is_binary);
static_assert(KindTraits<Sub>::is_binary);
static_assert(!KindTraits<Sub>::is_commutative);
static_assert(KindTraits<Add>::is_binary);
static_assert(KindTraits<Add>::is_commutative);

template <class K>
__device__ __forceinline__ int arity_code() {
    if constexpr (KindTraits<K>::is_unary) return 1;
    if constexpr (KindTraits<K>::is_binary) return 2;
    return 0;
}

__global__ void smoke_kernel(int* out) {
    out[0] = KindTraits<Undef>::disc;
    out[1] = KindTraits<Var1>::disc;
    out[2] = arity_code<Exp>();
    out[3] = arity_code<Mul>();
    out[4] = KindTraits<Add>::is_commutative ? 1 : 0;
    out[5] = KindTraits<NegInf>::is_finite ? 1 : 0;
}

