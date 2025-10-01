#ifndef FTCI_STATICRNNACCOUT_HPP
#define FTCI_STATICRNNACCOUT_HPP

#include "../instruction.hpp"

namespace mz::ftci::instruction {

    struct STATICRNNACCOUT: public instruction {
        public:
            explicit STATICRNNACCOUT(const std::size_t ir_in = 2, const std::size_t gpr_in = 2, const std::size_t or_out = 2, const std::size_t gpr_out = 2,
                const std::size_t max_history = 100, const std::size_t max_layers = 3, const std::size_t max_batch_size = 5120, const std::string& activation_function = "tanh");
            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            std::size_t memory_budget() const override;

        private:
            torch::nn::RNNOptions::nonlinearity_t activation_function;
            std::size_t ir_in;
            std::size_t gpr_in;
            std::size_t or_out;
            std::size_t gpr_out;
            std::size_t max_history;
            std::size_t max_layers;
            std::size_t max_batch_size;
    };

}

#endif
