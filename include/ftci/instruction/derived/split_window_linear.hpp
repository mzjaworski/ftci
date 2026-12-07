//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_SPLIT_WINDOW_LINEAR_HPP
#define FTCI_SPLIT_WINDOW_LINEAR_HPP

#include "../../utils/activation_function.hpp"
#include "../instruction.hpp"

namespace mz::ftci::instruction {

    struct split_window_linear: public instruction {
        public:
            explicit split_window_linear(const std::size_t max_in_reg_1 = 2, const std::size_t max_in_reg_2 = 2, const std::size_t max_out_reg_1 = 2,
                const std::size_t max_out_reg_2 = 2, const std::size_t max_window = 2, const double dropout = 0.0, const std::string& gpr_activation_function = "tanh", const std::string& or_activation_function = "tanh");
            void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            std::size_t memory_budget() const override;

        private:
            const mz::ftci::utils::activation_function::value_type gpr_activation_function;
            const mz::ftci::utils::activation_function::value_type or_activation_function;
            const double dropout;

            const std::size_t max_window;
            const std::size_t max_in_reg_1;
            const std::size_t max_in_reg_2;
            const std::size_t max_out_reg_1;
            const std::size_t max_out_reg_2;
    };

}

#endif
