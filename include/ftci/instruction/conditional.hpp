#ifndef CONDITIONAL_HPP
#define CONDITIONAL_HPP

#include "instruction.hpp"

namespace mz::ftci::instruction::conditional {

    struct AGE: public instruction { // All Greater Equal
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

    struct SGE: public instruction { // Some Greater Equal
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

    struct ALE: public instruction { // All Greater Equal
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

    struct SLE: public instruction { // Some Greater Equal
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

    struct AGT: public instruction { // All Greater Equal
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

    struct SGT: public instruction { // Some Greater Equal
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

    struct ALT: public instruction { // All Greater Equal
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

    struct SLT: public instruction { // Some Greater Equal
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

    struct AEQ: public instruction { // All Greater Equal
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

    struct SEQ: public instruction { // Some Greater Equal
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

}

#endif
