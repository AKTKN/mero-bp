#pragma once

#include <cmath>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

namespace mero_test {

inline void require(bool condition, const char* expression, const char* file, int line) {
    if (!condition) {
        throw std::runtime_error(std::string(file) + ':' + std::to_string(line) +
                                 ": " + expression);
    }
}

inline bool within_ulps(double actual, double expected, unsigned ulps = 2) {
    for (unsigned step = 0; step <= ulps; ++step) {
        if (actual == expected) {
            return true;
        }
        expected = std::nextafter(expected, actual);
    }
    return false;
}

inline bool exact(double actual, double expected) {
    return actual == expected && std::signbit(actual) == std::signbit(expected);
}

template <typename Exception, typename Action>
bool throws(Action&& action) {
    try {
        action();
    } catch (const Exception&) {
        return true;
    }
    return false;
}

template <typename Action>
int run(Action&& action) {
    try {
        action();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

} // namespace mero_test

#define REQUIRE(...) ::mero_test::require((__VA_ARGS__), #__VA_ARGS__, __FILE__, __LINE__)
