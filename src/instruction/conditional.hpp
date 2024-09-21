#ifndef CONDITIONAL_HPP
#define CONDITIONAL_HPP

#include "instruction.hpp"

namespace mz::ftci::instruction::conditional {

    class AGE: public instruction { // All Greater Equal
        void execute(std::shared_ptr<mz::ftci::program_state> ps, const std::vector<float>& opcodes) const override {
            const auto lhs = opcodes[ps->pc++];
            const auto rhs = opcodes[ps->pc++];

            const torch::Tensor comparison = torch::ge(ps->_gpr[lhs], ps->_gpr[rhs]);
            ps->sr.condition_flag = torch::all(comparison).to(torch::kCPU).item<bool>();
        }
    };

    class SGE: public instruction { // Some Greater Equal
        void execute(std::shared_ptr<mz::ftci::program_state> ps, const std::vector<float>& opcodes) const override {
            const auto lhs = opcodes[ps->pc++];
            const auto rhs = opcodes[ps->pc++];

            const torch::Tensor comparison = torch::ge(ps->_gpr[lhs], ps->_gpr[rhs]);
            ps->sr.condition_flag = torch::any(comparison).to(torch::kCPU).item<bool>();
        }
    };

    class ALE: public instruction { // All Greater Equal
        void execute(std::shared_ptr<mz::ftci::program_state> ps, const std::vector<float>& opcodes) const override {
            const auto lhs = opcodes[ps->pc++];
            const auto rhs = opcodes[ps->pc++];

            const torch::Tensor comparison = torch::le(ps->_gpr[lhs], ps->_gpr[rhs]);
            ps->sr.condition_flag = torch::all(comparison).to(torch::kCPU).item<bool>();
        }
    };

    class SLE: public instruction { // Some Greater Equal
        void execute(std::shared_ptr<mz::ftci::program_state> ps, const std::vector<float>& opcodes) const override {
            const auto lhs = opcodes[ps->pc++];
            const auto rhs = opcodes[ps->pc++];

            const torch::Tensor comparison = torch::le(ps->_gpr[lhs], ps->_gpr[rhs]);
            ps->sr.condition_flag = torch::any(comparison).to(torch::kCPU).item<bool>();
        }
    };

    class AGT: public instruction { // All Greater Equal
        void execute(std::shared_ptr<mz::ftci::program_state> ps, const std::vector<float>& opcodes) const override {
            const auto lhs = opcodes[ps->pc++];
            const auto rhs = opcodes[ps->pc++];

            const torch::Tensor comparison = torch::gt(ps->_gpr[lhs], ps->_gpr[rhs]);
            ps->sr.condition_flag = torch::all(comparison).to(torch::kCPU).item<bool>();
        }
    };

    class SGT: public instruction { // Some Greater Equal
        void execute(std::shared_ptr<mz::ftci::program_state> ps, const std::vector<float>& opcodes) const override {
            const auto lhs = opcodes[ps->pc++];
            const auto rhs = opcodes[ps->pc++];

            const torch::Tensor comparison = torch::gt(ps->_gpr[lhs], ps->_gpr[rhs]);
            ps->sr.condition_flag = torch::any(comparison).to(torch::kCPU).item<bool>();
        }
    };

    class ALT: public instruction { // All Greater Equal
        void execute(std::shared_ptr<mz::ftci::program_state> ps, const std::vector<float>& opcodes) const override {
            const auto lhs = opcodes[ps->pc++];
            const auto rhs = opcodes[ps->pc++];

            const torch::Tensor comparison = torch::lt(ps->_gpr[lhs], ps->_gpr[rhs]);
            ps->sr.condition_flag = torch::all(comparison).to(torch::kCPU).item<bool>();
        }
    };

    class SLT: public instruction { // Some Greater Equal
        void execute(std::shared_ptr<mz::ftci::program_state> ps, const std::vector<float>& opcodes) const override {
            const auto lhs = opcodes[ps->pc++];
            const auto rhs = opcodes[ps->pc++];

            const torch::Tensor comparison = torch::lt(ps->_gpr[lhs], ps->_gpr[rhs]);
            ps->sr.condition_flag = torch::any(comparison).to(torch::kCPU).item<bool>();
        }
    };


    class AEQ: public instruction { // All Greater Equal
        void execute(std::shared_ptr<mz::ftci::program_state> ps, const std::vector<float>& opcodes) const override {
            const auto lhs = opcodes[ps->pc++];
            const auto rhs = opcodes[ps->pc++];

            const torch::Tensor comparison = torch::isclose(ps->_gpr[lhs], ps->_gpr[rhs]);
            ps->sr.condition_flag = torch::all(comparison).to(torch::kCPU).item<bool>();
        }
    };

    class SEQ: public instruction { // Some Greater Equal
        void execute(std::shared_ptr<mz::ftci::program_state> ps, const std::vector<float>& opcodes) const override {
            const auto lhs = opcodes[ps->pc++];
            const auto rhs = opcodes[ps->pc++];

            const torch::Tensor comparison = torch::isclose(ps->_gpr[lhs], ps->_gpr[rhs]);
            ps->sr.condition_flag = torch::any(comparison).to(torch::kCPU).item<bool>();
        }
    };

}

#endif
