//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_INSTRUCTION_SET_HPP
#define FTCI_INSTRUCTION_SET_HPP

#include "../instruction/instruction.hpp"
#include <vector>
#include <memory>
#include <cmath>

namespace mz::ftci::interpreter {

    class instruction_set {
        public:
            instruction_set() = default;

            void add_instruction(const std::shared_ptr<mz::ftci::instruction::instruction>& instruction);
            const std::vector<std::shared_ptr<mz::ftci::instruction::instruction>>& get_instructions() const;

            const std::shared_ptr<mz::ftci::instruction::instruction>& operator[](const size_t index) const;
            const std::shared_ptr<mz::ftci::instruction::instruction>& operator[](const std::floating_point auto index) const {
                const size_t casted_index = std::round(std::abs(index));
                return (*this)[casted_index];
            }

        private:
            std::vector<std::shared_ptr<mz::ftci::instruction::instruction>> instructions;
    };

}

#endif
