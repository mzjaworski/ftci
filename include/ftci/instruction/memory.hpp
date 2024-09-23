#ifndef MEMORY_HPP
#define MEMORY_HPP

#include "instruction.hpp"

namespace mz::ftci::instruction::memory {

    struct MOVIN: public instruction {
        public:
            /**
            * number of consumed opcodes varies for this instruction, it all depends on the input size shape so it can be freely modified by the user
            */
            explicit MOVIN(const size_t opcode_cost = 3);

        public:
            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

    struct MOVOUT: public instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

    struct MOVGP: public instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

    struct MOVCNS: public instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

}

#endif
