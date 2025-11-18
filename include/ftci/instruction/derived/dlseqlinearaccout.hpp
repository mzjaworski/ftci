#ifndef FTCI_DLSEQLINEARACCOUT_HPP
#define FTCI_DLSEQLINEARACCOUT_HPP

#include "../../utils/activation_function.hpp"
#include "../instruction.hpp"

namespace mz::ftci::instruction {

    struct DLSEQLINEARACCOUT: public instruction {
        public:
            explicit DLSEQLINEARACCOUT(const std::size_t max_in_reg_1 = 2, const std::size_t max_in_reg_2 = 2, const std::size_t max_out_reg_1 = 2,
                const std::size_t max_out_reg_2 = 2, const std::size_t max_window = 2, const std::string& gpr_activation_function = "tanh", const std::string& or_activation_function = "tanh");
            void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            std::size_t memory_budget() const override;

        private:
            mz::ftci::utils::activation_function::value_type gpr_activation_function;
            mz::ftci::utils::activation_function::value_type or_activation_function;
            std::size_t max_window;
            std::size_t max_in_reg_1;
            std::size_t max_in_reg_2;
            std::size_t max_out_reg_1;
            std::size_t max_out_reg_2;
    };

}

#endif
