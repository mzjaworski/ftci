//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_BLINEARACCOUT_HPP
#define FTCI_BLINEARACCOUT_HPP

#include "../../utils/activation_function.hpp"
#include "../instruction.hpp"

namespace mz::ftci::instruction {

    struct BLINEARACCOUT: public instruction {
        public:
            explicit BLINEARACCOUT(const std::size_t max_in_reg = 2, const std::size_t max_gpr_reg = 2, const std::size_t max_out_reg = 2, const std::string& activation_function = "tanh");
            void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            std::size_t memory_budget() const override;

        private:
            mz::ftci::utils::activation_function::value_type activation_function;
            std::size_t max_in_reg;
            std::size_t max_gpr_reg;
            std::size_t max_out_reg;
    };

}

#endif
