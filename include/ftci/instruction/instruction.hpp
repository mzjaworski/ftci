#ifndef INSTRUCTION_HPP
#define INSTRUCTION_HPP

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
            size_t opcode_budget() const;

        // protected:
        public: // this cannot be protected for now as pybind11 publicist pattern somehow fails on this
            /**
             * Instruction logic that should be implemented by the users.
             * @param ps
             * @param opcodes
             */
            virtual void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes);

            /**
             * Specifies possible boundary adjustments with valid entries resulting after execution of the operation.
             * This is useful in situations where we want to specify that eg. N entries of some K-th dimension
             * got consumed in order to produce N+1-th entry
             * @param ps
             * @param opcodes
             */
            virtual void adjust_input_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes);

            /**
            * Estimates function codomain using interval arithmetic
            * TODO: IMPLEMENT
            * @param ps
            * @param opcodes
            */
            virtual void adjust_codomain(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes);

        protected:
            size_t _opcode_budget; // maximum allowed opcode count that can be consumed during execution of this instruction

    };

}

#endif //INSTRUCTION_HPP
