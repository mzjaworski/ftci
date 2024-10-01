#ifndef MOVIN_HPP
#define MOVIN_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct MOVIN: public instruction {
        public:
            /**
            * number of consumed opcodes varies for this instruction, it all depends on the input size shape so it can be freely modified by the user
            */
            explicit MOVIN(const size_t opcode_cost = 3);

        public:
            void adjust_input_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
