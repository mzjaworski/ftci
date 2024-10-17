#ifndef LINEAR_HPP
#define LINEAR_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct LINEAR: public instruction {
        public:
            explicit LINEAR(std::size_t in_reg = 2, std::size_t out_reg = 2);
            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            std::size_t memory_budget() const override;

        private:
            int in_reg;
            int out_reg;
            int bias_start_offset;
            int bias_end_offset;
    };

}

#endif
