#ifndef COUNTER_HPP
#define COUNTER_HPP

#include <cstddef>

namespace mz::ftci::msc {

    class counter {
        private:
            size_t value;

        public:
            counter(size_t value = 0) : value(value) {}

            // Disable copy and move constructors
            counter(const counter&) = delete;
            counter(counter&&) = delete;

            // Disable copy and move assignment operators
            counter& operator=(const counter&) = delete;
            counter& operator=(counter&&) = delete;

            // allow incrementing
            counter& operator++() {
                ++value;
                return *this;
            }

            counter operator++(int) {
                return value++;
            }

            counter& operator+=(const size_t increment) {
                value += increment;
                return *this;
            }

            friend counter operator+(const counter& lhs, const size_t rhs) {
                return lhs.value + rhs;
            }

            // explicitly prohibit decrementing
            counter& operator--() = delete;
            counter operator--(int) = delete;
            counter& operator-=(const size_t) = delete;
            friend counter operator-(const counter&, const size_t) = delete;

            operator size_t() const {
                return value;
            }
    };

}

#endif
