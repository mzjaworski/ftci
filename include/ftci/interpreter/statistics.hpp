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

    class statistics {
        public:
            // statistic types that cna be tracked
            enum class type: char8_t {
                instructions_executed = 0,
                external_memory_access = 1,
                input_register_access = 2,
                output_register_access = 3,
                LAST_UNUSED = 4,
            };

        public:
            statistics();

            void set(type key, double value);
            void increment(type key, double amount = 1.0);

            double get(type key) const;
            std::string dump() const;

        private:
            // Store statistics as a fixed-size array for efficiency
            std::array<double, static_cast<size_t>(type::LAST_UNUSED)> stats;
    };

}

#endif
