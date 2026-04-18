#pragma once

// rewrite::meta  — rule metadata.
//
// `Tag<"...">` is the default "just a name" form. `Priority` is reserved
// for a declared ordering hint with no load-bearing semantics.

#include <cstddef>

namespace rewrite::meta {

template <size_t N>
struct fixed_string {
    char data[N]{};
    constexpr fixed_string(const char (&s)[N]) {
        for (size_t i = 0; i < N; ++i) data[i] = s[i];
    }
};

template <fixed_string S>
struct Tag {
    static constexpr const char* name = S.data;
};

template <int P>
struct Priority {
    static constexpr int value = P;
};

struct DefaultMeta {
    static constexpr const char* name = "<anonymous>";
    static constexpr int priority = 0;
};

}  // namespace rewrite::meta

namespace rewrite {
    using meta::DefaultMeta;
}
