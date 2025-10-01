#ifndef FTCI_STATICCASUALCONV1DACCOUT_HPP
#define FTCI_STATICCASUALCONV1DACCOUT_HPP

#include "../../utils/activation_function.hpp"
#include "../instruction.hpp"

namespace mz::ftci::instruction {

    struct STATICCASUALCONV1DACCOUT: public instruction {
        public:
            explicit STATICCASUALCONV1DACCOUT(const std::size_t ir_in = 2, const std::size_t gpr_in = 2, const std::size_t or_out = 2, const std::size_t gpr_out = 2,
                const std::size_t max_kernel = 100, const std::size_t max_dilation = 10, const std::string& activation_function = "tanh");
            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            std::size_t memory_budget() const override;

        private:
            mz::ftci::utils::activation_function::value_type activation_function;
            std::size_t ir_in;
            std::size_t gpr_in;
            std::size_t or_out;
            std::size_t gpr_out;
            std::size_t max_kernel;
            std::size_t max_dilation;
            std::size_t stride;
    };

}

#endif
