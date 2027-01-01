// SPDX-License-Identifier: BSD-3-Clause
// Write what C LIBSVM gives for the cases of crates/libsvm/tests/c_cases/cases.txt:
//
//   g++ -O3 -o /tmp/c_cases scripts/c_cases.cpp vendor/libsvm/svm.cpp
//   /tmp/c_cases < crates/libsvm/tests/c_cases/cases.txt > crates/libsvm/tests/c_cases/expected.txt
//
// Run it with glibc 2.43 or older. Since glibc 2.44, tanh is correctly rounded and a few cases with
// the sigmoid kernel end in other digits: put those cases, each with its line "case N", from a
// run with glibc 2.44 or newer into expected_rounded_tanh.txt.
//
// For each case: the messages of the training, the model file, and for each row the decision
// values and then the label and the probabilities, if the model has them. All cases run in one
// process, because the training of probabilities uses rand().
#include "../vendor/libsvm/svm.h"
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

static void print(const char *text) { std::fputs(text, stdout); }

static void run(const std::string &options, const std::vector<std::string> &lines) {
    svm_parameter p = {};
    std::vector<int> weight_label;
    std::vector<double> weight;
    std::istringstream in(options);
    for (std::string name, value; in >> name >> value;) {
        const double v = std::atof(value.c_str());
        switch (name.at(1)) {
        case 's': p.svm_type = static_cast<int>(v); break;
        case 't': p.kernel_type = static_cast<int>(v); break;
        case 'd': p.degree = static_cast<int>(v); break;
        case 'g': p.gamma = v; break;
        case 'r': p.coef0 = v; break;
        case 'c': p.C = v; break;
        case 'e': p.eps = v; break;
        case 'p': p.p = v; break;
        case 'n': p.nu = v; break;
        case 'h': p.shrinking = static_cast<int>(v); break;
        case 'm': p.cache_size = v; break;
        case 'b': p.probability = static_cast<int>(v); break;
        case 'w':
            weight_label.push_back(std::atoi(name.c_str() + 2));
            weight.push_back(v);
            break;
        default: std::exit(1);
        }
    }
    p.nr_weight = static_cast<int>(weight.size());
    p.weight_label = weight_label.data();
    p.weight = weight.data();

    std::vector<double> labels;
    std::vector<std::vector<svm_node>> rows;
    int max_index = 0;
    for (const std::string &line : lines) {
        std::istringstream fields(line);
        std::string field;
        if (!(fields >> field)) std::exit(1); // A blank line is not a row.
        labels.push_back(std::atof(field.c_str()));
        rows.emplace_back();
        while (fields >> field) {
            const std::size_t colon = field.find(':');
            if (colon == std::string::npos) std::exit(1);
            const int index = std::atoi(field.c_str());
            rows.back().push_back({index, std::atof(field.c_str() + colon + 1)});
            if (index > max_index) max_index = index;
        }
        rows.back().push_back({-1, 0.0});
    }
    // svm-train does the same.
    if (p.gamma == 0 && max_index > 0) p.gamma = 1.0 / max_index;

    std::vector<svm_node *> x;
    for (auto &row : rows) x.push_back(row.data());
    svm_problem problem = {static_cast<int>(rows.size()), labels.data(), x.data()};
    if (const char *error = svm_check_parameter(&problem, &p)) {
        std::fprintf(stderr, "%s\n", error);
        std::exit(1);
    }
    svm_model *model = svm_train(&problem, &p);
    std::fflush(stdout);
    char path[] = "/tmp/c_cases_model_XXXXXX";
    const int descriptor = mkstemp(path);
    if (descriptor < 0) std::exit(1);
    const bool saved = close(descriptor) == 0 && svm_save_model(path, model) == 0;
    FILE *file = saved ? std::fopen(path, "r") : nullptr;
    if (file == nullptr) {
        std::remove(path);
        std::exit(1);
    }
    for (int c; (c = std::fgetc(file)) != EOF;) std::putchar(c);
    std::fclose(file);
    std::remove(path);

    const int classes = svm_get_nr_class(model);
    const bool regression = p.svm_type == EPSILON_SVR || p.svm_type == NU_SVR;
    const int count = regression || p.svm_type == ONE_CLASS ? 1 : classes * (classes - 1) / 2;
    for (const svm_node *row : x) {
        std::vector<double> values(static_cast<std::size_t>(count) + 1);
        svm_predict_values(model, row, values.data());
        for (int i = 0; i < count; i++) std::printf("%.17g ", values[static_cast<std::size_t>(i)]);
        if (p.probability && !regression && svm_check_probability_model(model)) {
            std::vector<double> chances(static_cast<std::size_t>(classes) + 2);
            std::printf("| %.17g", svm_predict_probability(model, row, chances.data()));
            for (int i = 0; i < (p.svm_type == ONE_CLASS ? 2 : classes); i++)
                std::printf(" %.17g", chances[static_cast<std::size_t>(i)]);
        }
        std::putchar('\n');
    }
    svm_free_and_destroy_model(&model);
}

int main() {
    svm_set_print_string_function(&print);
    std::string options;
    std::vector<std::string> lines;
    bool more = true;
    while (more) {
        std::string line;
        more = static_cast<bool>(std::getline(std::cin, line));
        // std::cin reads through stdin, which alone knows about a read error. The case that
        // was being read is not complete then.
        if (!more && std::ferror(stdin) != 0) return 1;
        if (!more || line.rfind("case ", 0) == 0) {
            if (!options.empty()) {
                if (lines.empty()) return 1; // The input broke off after the header.
                run(options, lines);
            } else if (!more) {
                return 1; // The input holds no case.
            }
            lines.clear();
            if (more) {
                const std::size_t start = line.find(" -");
                std::printf("%s\n", line.substr(0, start).c_str());
                options = line.substr(start);
            }
        } else {
            if (options.empty()) return 1; // No case holds this line.
            lines.push_back(line);
        }
    }
    if (std::fflush(stdout) != 0 || std::ferror(stdout) != 0) return 1;
}
