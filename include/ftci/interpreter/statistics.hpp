//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_STATISTICS_HPP
#define FTCI_STATISTICS_HPP

#include <string>
#include <array>

namespace mz::ftci::interpreter {

    /**
     * @brief accumulates execution and access counts for a program state.
     *
     * counts start at zero. instruction execution updates the counters, and
     * custom instructions can record additional accesses through increment().
     */
    class statistics {
        public:
            /// selects one of the counters tracked during execution.
            enum class type: char8_t {
                instructions_executed = 0, ///< executed instructions
                external_memory_access = 1, ///< access count reported for the data store
                input_register_access = 2, ///< reads from input registers
                output_register_access = 3, ///< writes to output registers
                LAST_UNUSED = 4, ///< marks the end of the counter keys
            };

        public:
            /// initializes all counters to zero.
            statistics();

            /**
             * @brief adds a value to the selected counter.
             * @param key counter to update
             * @param value amount to add to the existing count
             */
            void set(type key, double value);

            /**
             * @brief increments the selected counter.
             * @param key counter to update
             * @param amount amount to add to the existing count
             */
            void increment(type key, double amount = 1.0);

            /**
             * @brief looks up a counter by key.
             * @param key counter to read
             * @return accumulated value of the counter
             */
            double get(type key) const;

            /**
             * @brief formats the current counters as text.
             * @return one line per counter in key order
             */
            std::string dump() const;

        private:
            std::array<double, static_cast<size_t>(type::LAST_UNUSED)> stats;
    };

}

#endif
