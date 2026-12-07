//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#include "../../include/ftci/interpreter/statistics.hpp"

#include <iostream>
#include <sstream>

mz::ftci::interpreter::statistics::statistics(): stats() { stats.fill(0.0); }

void mz::ftci::interpreter::statistics::set(type key, double value) {
    stats[static_cast<size_t>(key)] += static_cast<double>(value);
}

void mz::ftci::interpreter::statistics::increment(type key, double amount) {
    stats[static_cast<size_t>(key)] += amount;
}

double mz::ftci::interpreter::statistics::get(type key) const {
    return stats[static_cast<size_t>(key)];
}

std::string mz::ftci::interpreter::statistics::dump() const {
    std::ostringstream output;
    for (size_t i = 0; i < static_cast<size_t>(type::LAST_UNUSED); ++i) {
        output << "statistics[" << i << "] = " << stats[i] << std::endl;
    }
    return output.str();
}
