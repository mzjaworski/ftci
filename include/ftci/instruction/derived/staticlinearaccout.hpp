#ifndef FTCI_STATICLINEARACCOUT_HPP
#define FTCI_STATICLINEARACCOUT_HPP

#include "../../utils/activation_function.hpp"
#include "../instruction.hpp"

namespace mz::ftci::instruction {

    struct STATICLINEARACCOUT: public instruction {
        public:
            explicit STATICLINEARACCOUT(const std::size_t ir_in = 2, const std::size_t gpr_in = 2, const std::size_t or_out = 2, const std::size_t gpr_out = 2, const std::string& activation_function = "tanh");
            void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            std::size_t memory_budget() const override;

        private:
            mz::ftci::utils::activation_function::value_type activation_function;
            std::size_t ir_in;
            std::size_t gpr_in;
            std::size_t or_out;
            std::size_t gpr_out;
    };

}

#endif
