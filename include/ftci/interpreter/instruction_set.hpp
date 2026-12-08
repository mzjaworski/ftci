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

    /**
     * @brief stores the instructions available to an interpreter in registration order.
     *
     * selector indices wrap modulo the number of registered instructions.
     * lookup requires at least one registered instruction.
     */
    class instruction_set {
        public:
            /// creates an empty instruction set.
            instruction_set() = default;

            /**
             * @brief appends an instruction to the end of the set.
             * @param instruction instruction to associate with the next selector index
             */
            void add_instruction(const std::shared_ptr<mz::ftci::instruction::instruction>& instruction);

            /**
             * @brief exposes the instructions in registration order.
             * @return reference to the instruction vector
             */
            const std::vector<std::shared_ptr<mz::ftci::instruction::instruction>>& get_instructions() const;

            /**
             * @brief selects an instruction by index, wrapping at the end of the set.
             * @param index selector index before wrapping
             * @return reference to the selected instruction pointer
             */
            const std::shared_ptr<mz::ftci::instruction::instruction>& operator[](const size_t index) const;

            /**
             * @brief converts a floating point selector to an instruction index.
             * @param index selector whose absolute value is rounded to the nearest integer
             * @return reference to the selected instruction pointer after wrapping
             *
             * halfway values round up after taking the absolute value.
             */
            const std::shared_ptr<mz::ftci::instruction::instruction>& operator[](const std::floating_point auto index) const {
                const size_t casted_index = std::round(std::abs(index));
                return (*this)[casted_index];
            }

        private:
            std::vector<std::shared_ptr<mz::ftci::instruction::instruction>> instructions;
    };

}

#endif
