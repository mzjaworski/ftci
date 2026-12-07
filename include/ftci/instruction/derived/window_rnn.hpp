//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_WINDOW_RNN_HPP
#define FTCI_WINDOW_RNN_HPP

#include "../instruction.hpp"

namespace mz::ftci::instruction {

    struct window_rnn: public instruction {
        public:
            explicit window_rnn(const std::size_t max_in_reg_1 = 2, const std::size_t max_in_reg_2 = 2, const std::size_t max_out_reg_1 = 2,
                const std::size_t max_out_reg_2 = 2, const std::size_t max_history = 100, const std::size_t max_layers = 3, const std::size_t max_batch_size = 5120, const std::string& activation_function = "tanh");
            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            std::size_t memory_budget() const override;

        private:
            torch::nn::RNNOptions::nonlinearity_t activation_function;
            std::size_t max_in_reg_1;
            std::size_t max_in_reg_2;
            std::size_t max_out_reg_1;
            std::size_t max_out_reg_2;
            std::size_t max_history;
            std::size_t max_layers;
            std::size_t max_batch_size;
    };

}

#endif
