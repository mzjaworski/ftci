#include "../../../include/ftci/instruction/derived/staticlinearaccout.hpp"
#include "../../../include/ftci/utils/range.hpp"

mz::ftci::instruction::STATICLINEARACCOUT::STATICLINEARACCOUT(const std::size_t ir_in, const std::size_t gpr_in, const std::size_t or_out, const std::size_t gpr_out, const std::string& activation_function):
    instruction(1 + ir_in + gpr_in + or_out + gpr_out), activation_function(mz::ftci::utils::activation_function::lookup(activation_function)), ir_in(ir_in), gpr_in(gpr_in), or_out(or_out), gpr_out(gpr_out) {}

void mz::ftci::instruction::STATICLINEARACCOUT::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    // compute parameters
    const std::size_t bias_start_offset = (ir_in + gpr_in) * (or_out + gpr_out);

    const torch::Tensor memory = ps->_dst[opcodes[0]];
    const torch::Tensor weight = memory.narrow(0, 0, static_cast<long>(bias_start_offset)).view({static_cast<long>(or_out + gpr_out), static_cast<long>(ir_in + gpr_in)});
    const torch::Tensor bias = memory.narrow(0, static_cast<long>(bias_start_offset), static_cast<long>(or_out + gpr_out));

    std::vector<torch::Tensor> data_tensors;
    data_tensors.reserve(ir_in + gpr_in);

    for (std::size_t i = 0; i < ir_in; ++i) {
        const auto source = opcodes[1 + gpr_out + or_out + gpr_in + i];
        data_tensors.push_back(ps->_ir[source]);
    }

    for (std::size_t i = 0; i < gpr_in; ++i) {
        const auto source = opcodes[1 + gpr_out + or_out + i];
        data_tensors.push_back(ps->_gpr[source]);
    }

    torch::Tensor data = torch::stack(data_tensors).transpose(0, 1);
    data = activation_function(torch::nn::functional::linear(data, weight, bias)).transpose(0, 1);

    for (std::size_t i = 0; i < or_out; ++i) {
        const auto destination = opcodes[1 + gpr_out + i];
        const long source = i;
        ps->_or[destination] = ps->_or[destination] + data[source];
    }

    for (std::size_t i = 0; i < gpr_out; ++i) {
        const auto destination = opcodes[1 + i];
        const long source = or_out + i;
        ps->_gpr[destination].set_data(data[source]);
    }
}

void mz::ftci::instruction::STATICLINEARACCOUT::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    std::vector<std::tuple<std::vector<int64_t>, std::vector<int64_t>>> ranges;
    ranges.reserve(ir_in + gpr_in);

    for (std::size_t i = 0; i < ir_in; ++i) {
        const auto source = opcodes[1 + gpr_out + or_out + gpr_in + i];
        ranges.push_back(ps->_ir[source].get_range());
    }

    for (std::size_t i = 0; i < gpr_in; ++i) {
        const auto source = opcodes[1 + gpr_out + or_out + i];
        ranges.push_back(ps->_gpr[source].get_range());
    }

    const storage::index_range intersection = mz::ftci::utils::range::intersection(ranges);

    for (std::size_t i = 0; i < or_out; ++i) {
        const auto destination = opcodes[1 + gpr_out + i];
        ps->_or[destination].set_range(intersection);
    }

    for (std::size_t i = 0; i < gpr_out; ++i) {
        const auto destination = opcodes[1 + i];
        ps->_gpr[destination].set_range(intersection);
    }
}

void mz::ftci::instruction::STATICLINEARACCOUT::update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>&) {
    const std::size_t total_memory = ((ir_in + gpr_in) * (or_out + gpr_out)) + (or_out + gpr_out);

    ps->stats.increment(mz::ftci::interpreter::statistics::type::input_register_access, static_cast<float>(ir_in));
    ps->stats.increment(mz::ftci::interpreter::statistics::type::output_register_access, static_cast<float>(or_out));
    ps->stats.increment(mz::ftci::interpreter::statistics::type::external_memory_access, static_cast<float>(total_memory));
}

std::size_t mz::ftci::instruction::STATICLINEARACCOUT::memory_budget() const {
    return ((ir_in + gpr_in) * (or_out + gpr_out)) + (or_out + gpr_out);
}
