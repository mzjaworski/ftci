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

    /**
     * @brief tracks the current position in the opcode stream.
     *
     * the interpreter advances this counter as it reads selectors and operands.
     */
    class counter {
        private:
            size_t value;

        public:
            /**
             * @brief creates a counter at the supplied position.
             * @param value initial index in the opcode stream
             */
            counter(size_t value = 0);
            /// destroys the counter.
            ~counter() = default;

            /**
             * @brief initializes the counter from another position.
             * @param other counter whose value to copy
             */
            counter(const counter& other);

            /**
             * @brief copies another counter's position.
             * @param other counter whose value to assign
             * @return this counter
             */
            counter& operator=(const counter& other);

            /**
             * @brief advances by one position.
             * @return this counter after incrementing
             */
            counter& operator++();

            /**
             * @brief advances by one position and keeps a copy of the old value.
             * @return a counter at the previous position
             */
            counter operator++(int);

            /**
             * @brief advances by the supplied offset.
             * @param increment number of positions to advance
             * @return this counter after applying the offset
             */
            counter& operator+=(const size_t increment);

            /**
             * @brief computes a position relative to an existing counter.
             * @param lhs counter holding the starting position
             * @param rhs number of positions to advance
             * @return a counter at the resulting position
             */
            friend counter operator+(const counter& lhs, const size_t rhs) {
                return lhs.value + rhs;
            }

            // explicitly prohibit decrementing
            counter& operator--() = delete;
            counter operator--(int) = delete;
            counter& operator-=(const size_t) = delete;
            friend counter operator-(const counter&, const size_t) = delete;

            /**
             * @brief converts the counter to an array index.
             * @return current position in the opcode stream
             */
            operator size_t() const;
    };

}

#endif
