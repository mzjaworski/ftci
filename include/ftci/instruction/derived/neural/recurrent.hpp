#ifndef RECURRENT_HPP
#define RECURRENT_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct RECURRENT: public instruction {
        public:
            explicit RECURRENT(const std::size_t in_reg = 2, const std::size_t out_reg = 2, const std::size_t max_history = 100, const std::size_t max_layers = 3);
            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            std::size_t memory_budget() const override;

        private:
            std::size_t in_reg;
            std::size_t out_reg;
            std::size_t max_history;
            std::size_t max_layers;
    };

}

#endif
