//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_INSTRUCTION_HPP
#define FTCI_INSTRUCTION_HPP

#include "../interpreter/program_state.hpp"
#include <span>

namespace mz::ftci::instruction {

    /**
     * @brief defines the interface for built in and custom instructions.
     *
     * override execute() to read operands and update the program's registers.
     * register an instance with the interpreter context to give it a selector.
     */
    struct instruction {
        // protected:
        public: // this cannot be protected as pybind11 apparently does not like protected constructors with arguments
            /**
             * @param opcode_budget number of operands passed to execute(),
             * excluding the instruction selector
             */
            instruction(const size_t opcode_budget = 3);

        public:
            /// supports destruction through a base class pointer.
            virtual ~instruction() = default;

            /**
             * @brief runs the instruction and records its execution.
             * @param ps program state to update
             * @param opcodes operands for this call
             * @throws mz::ftci::exception::inconsistent_state if the instruction
             * leaves the program counter at a different position
             *
             * runs the codomain and index range hooks before execute(). updates
             * statistics and increments the executed instruction count afterward.
             */
            virtual void safe_execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes);

            /**
             * @brief returns the number of operands consumed by this instruction.
             * @return operand count excluding the instruction selector
             */
            virtual size_t opcode_budget() const;

            /**
             * @brief returns the instruction's data store budget in scalar values.
             * @return configured scalar budget for a data store row
             *
             * the base implementation returns zero.
             */
            virtual size_t memory_budget() const;

        // protected:
        public: // this cannot be protected for now as pybind11 publicist pattern somehow fails on this
            /**
             * @brief implements the instruction's operation.
             * @param ps state containing the input, working, output, and data store registers
             * @param opcodes operands without the instruction selector or padding
             * @throws std::logic_error if execution reaches the base implementation
             */
            virtual void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes);

            /**
             * @brief updates the valid index ranges associated with the operation.
             * @param ps state containing the affected registers
             * @param opcodes operands for this call
             */
            virtual void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes);

            /**
             * @brief provides a hook for estimating the operation's output bounds.
             * @param ps program state to update
             * @param opcodes operands for this call
             *
             * the base implementation leaves the state as supplied.
             */
            virtual void update_codomain(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes);

            /**
             * @brief records instruction specific statistics such as register accesses.
             * @param ps program state whose statistics to update
             * @param opcodes operands for this call
             */
            virtual void update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes);

        protected:
            size_t _opcode_budget; // maximum allowed opcode count that can be consumed during execution of this instruction

    };

}

#endif //INSTRUCTION_HPP
