//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_COUNTER_HPP
#define FTCI_COUNTER_HPP

#include <cstddef>

namespace mz::ftci::msc {

    class counter {
        private:
            size_t value;

        public:
            counter(size_t value = 0);
            ~counter() = default;

            counter(const counter& other);
            counter& operator=(const counter& other);

            // allow incrementing
            counter& operator++();
            counter operator++(int);
            counter& operator+=(const size_t increment);
            friend counter operator+(const counter& lhs, const size_t rhs) {
                return lhs.value + rhs;
            }

            // explicitly prohibit decrementing
            counter& operator--() = delete;
            counter operator--(int) = delete;
            counter& operator-=(const size_t) = delete;
            friend counter operator-(const counter&, const size_t) = delete;

            operator size_t() const;
    };

}

#endif
