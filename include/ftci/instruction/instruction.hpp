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

    // Abstract base class for all instructions
    struct instruction {
        // protected:
        public: // this cannot be protected as pybind11 apparently does not like protected constructors with arguments
            instruction(const size_t opcode_budget = 3); // span size forwarded to instruction

        public:
            virtual ~instruction() = default;

            /**
            * Executes instruction ensuring consistent state, adjusted input ranges and codomains
            * @param ps
            * @param opcodes
            */
            virtual void safe_execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes);

            /**
            * Opcode budget that should be allocated for this instruction
            */
            virtual size_t opcode_budget() const;

            /**
            * Additional external memory requirements of this instruction
            */
            virtual size_t memory_budget() const;

        // protected:
        public: // this cannot be protected for now as pybind11 publicist pattern somehow fails on this
            /**
             * Instruction logic that should be implemented by the users.
             * @param ps
             * @param opcodes
             */
            virtual void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes);

            /**
             * Updates valid index range of the registers involved in the requested operation.
             * This is useful in situations where for example we want to specify that N entries of some K-th dimension
             * got consumed in order to produce N+1-th entry
             * @param ps
             * @param opcodes
             */
            virtual void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes);

            /**
            * Updates estimated function codomain using interval arithmetic
            * TODO: IMPLEMENT
            * @param ps
            * @param opcodes
            */
            virtual void update_codomain(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes);

            /**
            * Updates statistics of the currently ran program (eg. number of executed instructions or number of memory accesses)
            * @param ps
            * @param opcodes
            */
            virtual void update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes);

        protected:
            size_t _opcode_budget; // maximum allowed opcode count that can be consumed during execution of this instruction

    };

}

#endif //INSTRUCTION_HPP
