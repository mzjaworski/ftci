#include "../../../include/ftci/instruction/derived/staticrnnaccout.hpp"
#include "../../../include/ftci/utils/range.hpp"
#include <torch/torch.h>

mz::ftci::instruction::STATICRNNACCOUT::STATICRNNACCOUT(const std::size_t ir_in, const std::size_t gpr_in, const std::size_t or_out, const std::size_t gpr_out, const std::size_t max_history, const std::size_t max_layers, const std::size_t max_batch_size, const std::string& activation_function):
    instruction(3 + gpr_out + or_out + gpr_in + ir_in), activation_function(torch::enumtype::kTanh{}), ir_in(ir_in), gpr_in(gpr_in), or_out(or_out), gpr_out(gpr_out), max_history(std::max(max_history, static_cast<std::size_t>(1))),
    max_layers(std::max(max_layers, static_cast<std::size_t>(1))), max_batch_size(std::max(max_batch_size, static_cast<std::size_t>(1))) {
    if (activation_function == "tanh") { this->activation_function = torch::enumtype::kTanh{}; } else
    if (activation_function == "relu") { this->activation_function = torch::enumtype::kReLU{}; } else
        throw std::runtime_error(std::format("unsupported activation function {} passed to RNNACCOUT", activation_function));
}

void mz::ftci::instruction::STATICRNNACCOUT::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {

    // compute parameters
    const std::size_t history_size = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_history + 1), static_cast<std::size_t>(1));
    const std::size_t layer_count = std::max(static_cast<std::size_t>(std::abs(opcodes[1])) % (max_layers + 1), static_cast<std::size_t>(1));

    // retrieve memory
    const torch::Tensor memory = ps->_dst[opcodes[2]];

    // assemble data tensor
    std::vector<torch::Tensor> data_tensors;
    data_tensors.reserve(ir_in + gpr_in);

    for (std::size_t i = 0; i < ir_in; ++i) {
        const auto source = opcodes[3 + gpr_out + or_out + gpr_in + i];
        data_tensors.push_back(ps->_ir[source].get_data());
    }

    for (std::size_t i = 0; i < gpr_in; ++i) {
        const auto source = opcodes[3 + gpr_out + or_out + i];
        data_tensors.push_back(ps->_gpr[source].get_data());
    }

    torch::Tensor data = torch::stack(data_tensors);
    data = torch::nn::functional::pad(data, torch::nn::functional::PadFuncOptions({static_cast<long>(history_size - 1), 0}));
    data = data.transpose(0, 1).unfold(0, static_cast<int64_t>(history_size), 1).transpose(1, 2);

    // spawn LSTM module
    torch::nn::RNN rnn = torch::nn::RNN(torch::nn::RNNOptions(static_cast<int64_t>(ir_in + gpr_in), static_cast<int64_t>(or_out + gpr_out)).num_layers(static_cast<int64_t>(layer_count)).batch_first(true).dropout(0.0).nonlinearity(activation_function));

    // move it to correct device and ensure it has correct type
    rnn->to(data.scalar_type());
    rnn->to(memory.device());

    // manually override weights and biases for each layer
    torch::OrderedDict<std::string, torch::Tensor> parameters = rnn->named_parameters();
    int64_t offset = 0;

    for (std::size_t i = 0; i < layer_count; ++i) {
        const int64_t input_dim = static_cast<int64_t>((i == 0) ? (ir_in + gpr_in) : (or_out + gpr_out));

        torch::Tensor w_ih = memory.narrow(0, offset, static_cast<int64_t>((or_out + gpr_out) * input_dim)).view({static_cast<int64_t>(or_out + gpr_out), input_dim});
        offset += static_cast<int64_t>((or_out + gpr_out) * input_dim);

        torch::Tensor w_hh = memory.narrow(0, offset, static_cast<int64_t>((or_out + gpr_out) * (or_out + gpr_out))).view({static_cast<int64_t>(or_out + gpr_out), static_cast<int64_t>(or_out + gpr_out)});
        offset += static_cast<int64_t>((or_out + gpr_out) * (or_out + gpr_out));

        torch::Tensor b_ih = memory.narrow(0, offset, static_cast<int64_t>(or_out + gpr_out));
        offset += static_cast<int64_t>(or_out + gpr_out);

        torch::Tensor b_hh = memory.narrow(0, offset, static_cast<int64_t>(or_out + gpr_out));
        offset += static_cast<int64_t>(or_out + gpr_out);

        parameters[std::format("weight_ih_l{}", i)].data().copy_(w_ih);
        parameters[std::format("weight_hh_l{}", i)].data().copy_(w_hh);
        parameters[std::format("bias_ih_l{}", i)].data().copy_(b_ih);
        parameters[std::format("bias_hh_l{}", i)].data().copy_(b_hh);
    }

    // force parameters to reside in contiguous memory
    rnn->to(data.device());
    // rnn->flatten_parameters(); for now its not needed!

    torch::Tensor final;
    {
        const std::size_t entry_count = static_cast<std::size_t>(data.size(0));
        std::vector<torch::Tensor> outputs; outputs.reserve(std::ceil(static_cast<float>(entry_count) / static_cast<float>(max_batch_size)));

        for (std::size_t i = 0; i < entry_count; i += max_batch_size) {
            const std::size_t batch_size = std::min(max_batch_size, entry_count - i);
            torch::Tensor batch = data.narrow(0, static_cast<int64_t>(i),  static_cast<int64_t>(batch_size));

            torch::Tensor state = torch::zeros({rnn->options.num_layers(), static_cast<int64_t>(batch_size), rnn->options.hidden_size()}, at::TensorOptions().dtype(data.dtype()).device(data.device()));

            torch::Tensor batch_output;
            std::tie(batch_output, std::ignore) = rnn->forward(batch, state);
            outputs.push_back(batch_output.index({torch::indexing::Slice(), -1}));
        }

        final = torch::cat(outputs, 0).transpose(0, 1);
    }

    // write data back into correct registers
    for (std::size_t i = 0; i < or_out; ++i) {
        const auto destination = opcodes[3 + gpr_out + i];
        const long source = static_cast<long>(i);
        ps->_or[destination] = ps->_or[destination] + final[source];
    }

    for (std::size_t i = 0; i < gpr_out; ++i) {
        const auto destination = opcodes[3 + i];
        const long source = static_cast<long>(or_out) + i;
        ps->_gpr[destination].set_data(final[source]);
    }
}

void mz::ftci::instruction::STATICRNNACCOUT::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {

    // compute parameters
    const std::size_t history_size = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_history + 1), static_cast<std::size_t>(1));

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

    // compute range intersection
    storage::index_range intersection = mz::ftci::utils::range::intersection(ranges);

    std::vector<int64_t> lower_bound = std::vector<int64_t>(intersection.lb().size(), 0.0);
    std::vector<int64_t> upper_bound = std::vector<int64_t>(intersection.ub().size(), 0.0);
    lower_bound.back() += static_cast<int64_t>(history_size - 1);

    intersection = intersection + storage::index_range(lower_bound, upper_bound);

    for (std::size_t i = 0; i < or_out; ++i) {
        const auto destination = opcodes[3 + gpr_out + i];
        ps->_or[destination].set_range(intersection);
    }

    for (std::size_t i = 0; i < gpr_out; ++i) {
        const auto destination = opcodes[3 + i];
        ps->_gpr[destination].set_range(intersection);
    }
}

void mz::ftci::instruction::STATICRNNACCOUT::update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t layer_count = std::max(static_cast<std::size_t>(std::abs(opcodes[1])) % (max_layers + 1), static_cast<std::size_t>(1));

    const std::size_t total_memory = (((or_out + gpr_out) * (ir_in + gpr_in)) + ((or_out + gpr_out) * (or_out + gpr_out)) + (2 * (or_out + gpr_out)))
        + (layer_count - 1) * (2 * ((or_out + gpr_out) * (or_out + gpr_out)) + (2 * (or_out + gpr_out)));

    ps->stats.increment(mz::ftci::interpreter::statistics::type::input_register_access, static_cast<float>(ir_in));
    ps->stats.increment(mz::ftci::interpreter::statistics::type::output_register_access, static_cast<float>(or_out));
    ps->stats.increment(mz::ftci::interpreter::statistics::type::external_memory_access, static_cast<float>(total_memory));
}

std::size_t mz::ftci::instruction::STATICRNNACCOUT::memory_budget() const {
    return (((or_out + gpr_out) * (ir_in + gpr_in)) + ((or_out + gpr_out) * (or_out + gpr_out)) + (2 * (or_out + gpr_out)))
        + (max_layers - 1) * (2 * ((or_out + gpr_out) * (or_out + gpr_out)) + (2 * (or_out + gpr_out)));
}
