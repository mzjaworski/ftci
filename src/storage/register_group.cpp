//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#include "../../include/ftci/storage/register_group.hpp"

mz::ftci::storage::register_group::register_group(const std::size_t number_of_registers, const std::function<memory_register()>& factory_function) {
    registers.reserve(number_of_registers);

    for (std::size_t index = 0; index < number_of_registers; index++) {
        registers.push_back(factory_function());
    }
}

mz::ftci::storage::register_group::register_group(const register_group& other): registers(other.registers.cbegin(), other.registers.cend()) {}

mz::ftci::storage::register_group& mz::ftci::storage::register_group::operator=(const register_group& other) {
    registers = std::vector<memory_register>(other.registers.cbegin(), other.registers.cend());
    return *this;
}

mz::ftci::storage::memory_register& mz::ftci::storage::register_group::operator[](const std::size_t index) {
    const std::size_t casted_index = index % registers.size();
    return registers[casted_index];
}

const std::vector<mz::ftci::storage::memory_register>& mz::ftci::storage::register_group::get_all() const {
    return registers;
}

std::string mz::ftci::storage::register_group::dump() const {
    std::ostringstream output;
    for (std::size_t i = 0; i < registers.size(); ++i) {
        output << registers[i].dump();
    }
    return output.str();
}
