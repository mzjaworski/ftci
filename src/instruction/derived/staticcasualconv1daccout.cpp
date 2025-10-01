#include "../../../include/ftci/instruction/derived/staticcasualconv1daccout.hpp"
#include "../../../include/ftci/utils/range.hpp"

mz::ftci::instruction::STATICCASUALCONV1DACCOUT::STATICCASUALCONV1DACCOUT(const std::size_t ir_in, const std::size_t gpr_in, const std::size_t or_out, const std::size_t gpr_out, const std::size_t max_kernel, const std::size_t max_dilation, const std::string& activation_function):
    instruction(3 + gpr_out + or_out + gpr_in + ir_in), activation_function(mz::ftci::utils::activation_function::lookup(activation_function)), ir_in(ir_in), gpr_in(gpr_in), or_out(or_out), gpr_out(gpr_out), max_kernel(max_kernel), max_dilation(max_dilation), stride(1) {}

void mz::ftci::instruction::STATICCASUALCONV1DACCOUT::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {

    // compute parameters
    const std::size_t kernel_size = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_kernel + 1), static_cast<std::size_t>(3));
    const std::size_t dilation = std::max(std::min(static_cast<std::size_t>(std::abs(opcodes[1])) % static_cast<std::size_t>(std::floor((kernel_size - 1) / stride)), max_dilation), static_cast<std::size_t>(1));
    const std::size_t padding = (kernel_size - 1) * dilation;

    // use this information to shape parameter tensor correctly
    const torch::Tensor memory = ps->_dst[opcodes[2]];
    const std::size_t weights_end = (ir_in + gpr_in) * (or_out + gpr_out) * kernel_size;

    // extract weights and parameters of the convolution
    const torch::Tensor weights = memory.slice(0, 0, weights_end).view({static_cast<long>(or_out + gpr_out), static_cast<long>(ir_in + gpr_in), static_cast<long>(kernel_size)});
    const torch::Tensor bias = memory.slice(0, weights_end, weights_end + (or_out + gpr_out));

    // assemble data tensor
    std::vector<torch::Tensor> data_tensors;
    data_tensors.reserve(ir_in + gpr_in);

    for (std::size_t i = 0; i < ir_in; ++i) {
        const auto source = opcodes[3 + gpr_out + or_out + gpr_in + i];
        data_tensors.push_back(ps->_ir[source]);
    }

    for (std::size_t i = 0; i < gpr_in; ++i) {
        const auto source = opcodes[3 + gpr_out + or_out + i];
        data_tensors.push_back(ps->_gpr[source]);
    }

    torch::Tensor data = torch::stack(data_tensors).unsqueeze_(0);

    // compute convolutions
    data = torch::nn::functional::pad(data, torch::nn::functional::PadFuncOptions({static_cast<long>(padding), 0}));
    data = torch::nn::functional::conv1d(data, weights, torch::nn::functional::Conv1dFuncOptions().bias(bias).dilation(static_cast<long>(dilation)).stride(static_cast<long>(stride)));
    data = activation_function(data).squeeze_(0);

    // write data back into correct registers
    for (std::size_t i = 0; i < or_out; ++i) {
        const auto destination = opcodes[3 + gpr_out + i];
        const long source = static_cast<long>(i);
        ps->_or[destination] = ps->_or[destination] + data[source];
    }

    for (std::size_t i = 0; i < gpr_out; ++i) {
        const auto destination = opcodes[3 + i];
        const long source = static_cast<long>(gpr_out) + i;
        ps->_gpr[destination].set_data(data[source]);
    }
}

void mz::ftci::instruction::STATICCASUALCONV1DACCOUT::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {

    // compute parameters
    const std::size_t kernel_size = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_kernel + 1), static_cast<std::size_t>(3));
    const std::size_t dilation = std::max(std::min(static_cast<std::size_t>(std::abs(opcodes[1])) % static_cast<std::size_t>(std::floor((kernel_size - 1) / stride)), max_dilation), static_cast<std::size_t>(1));
    const std::size_t padding = (kernel_size - 1) * dilation;

    std::vector<std::tuple<std::vector<int64_t>, std::vector<int64_t>>> ranges;
    ranges.reserve(ir_in + gpr_in);

    for (std::size_t i = 0; i < ir_in; ++i) {
        const auto source = opcodes[3 + gpr_out + or_out + gpr_in + i];
        ranges.push_back(ps->_ir[source].get_range());
    }

    for (std::size_t i = 0; i < gpr_in; ++i) {
        const auto source = opcodes[3 + gpr_out + or_out + i];
        ranges.push_back(ps->_gpr[source].get_range());
    }

    const storage::index_range intersection = mz::ftci::utils::range::intersection(ranges);

    std::vector<int64_t> lower_bound = std::vector<int64_t>(intersection.lb().size(), 0.0);
    std::vector<int64_t> upper_bound = std::vector<int64_t>(intersection.ub().size(), 0.0);
    lower_bound.back() += static_cast<int64_t>(padding);

    for (std::size_t i = 0; i < or_out; ++i) {
        const auto destination = opcodes[3 + gpr_out + i];
        ps->_or[destination].set_range(intersection);
    }

    for (std::size_t i = 0; i < gpr_out; ++i) {
        const auto destination = opcodes[3 + i];
        ps->_gpr[destination].set_range(intersection);
    }
}

void mz::ftci::instruction::STATICCASUALCONV1DACCOUT::update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t kernel_size = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_kernel + 1), static_cast<std::size_t>(3));
    const std::size_t total_memory = ((ir_in + gpr_in) * (or_out + gpr_out) * kernel_size) + (or_out + gpr_out);

    ps->stats.increment(mz::ftci::interpreter::statistics::type::input_register_access, static_cast<float>(ir_in));
    ps->stats.increment(mz::ftci::interpreter::statistics::type::output_register_access, static_cast<float>(or_out));
    ps->stats.increment(mz::ftci::interpreter::statistics::type::external_memory_access, static_cast<float>(total_memory));
}

std::size_t mz::ftci::instruction::STATICCASUALCONV1DACCOUT::memory_budget() const {
    return ((ir_in + gpr_in) * (or_out + gpr_out) * max_kernel) + (or_out + gpr_out);
}