// SPDX-License-Identifier: BSD-3-Clause
// Reuse the pinned upstream CLI parser; intercept only model output.
#include "svm.h"
#include <vector>
#include <cstring>
static int capture(const char *, const svm_model *);
#define svm_save_model capture
#define main upstream_main
#include "svm-train.c"
#undef main
#undef svm_save_model

static void number(FILE *out, double value, bool &first) {
    char text[64];
    snprintf(text, sizeof(text), "%.17g", value);
    fprintf(out, "%s%s%s", first ? "" : ",", text,
            strpbrk(text, ".eE") ? "" : ".0");
    first = false;
}
static int capture(const char *path, const svm_model *m) {
    FILE *out = fopen(path, "w");
    if (!out) return -1;
    bool first = true;
    const int pairs = m->nr_class * (m->nr_class - 1) / 2;
    fprintf(out, "{\"header_floats\":[");
    number(out, m->param.gamma, first);
    number(out, m->param.coef0, first);
    for (int i = 0; i < pairs; ++i) number(out, m->rho[i], first);
    if (m->probA) for (int i = 0; i < (m->param.svm_type >= EPSILON_SVR ? 1 : pairs); ++i) number(out, m->probA[i], first);
    if (m->probB) for (int i = 0; i < pairs; ++i) number(out, m->probB[i], first);
    if (m->prob_density_marks) for (int i = 0; i < 10; ++i) number(out, m->prob_density_marks[i], first);
    fprintf(out, "],\"sv_coef\":["); first = true;
    for (int j = 0; j < m->nr_class - 1; ++j)
        for (int i = 0; i < m->l; ++i) number(out, m->sv_coef[j][i], first);
    fprintf(out, "],\"support_vector_values\":["); first = true;
    for (int i = 0; i < m->l; ++i)
        for (const svm_node *n = m->SV[i]; n->index != -1; ++n) number(out, n->value, first);
    fprintf(out, "],\"labels_counts\":["); first = true;
    number(out, m->param.svm_type, first); number(out, m->param.kernel_type, first);
    number(out, m->param.degree, first); number(out, m->nr_class, first); number(out, m->l, first);
    if (m->label) for (int i = 0; i < m->nr_class; ++i) number(out, m->label[i], first);
    if (m->nSV) for (int i = 0; i < m->nr_class; ++i) number(out, m->nSV[i], first);
    // Row lengths and indices make sparse-vector structure observable.
    for (int i = 0; i < m->l; ++i) {
        int count = 0; for (const svm_node *n = m->SV[i]; n->index != -1; ++n) ++count;
        number(out, count, first);
        for (const svm_node *n = m->SV[i]; n->index != -1; ++n) number(out, n->index, first);
    }
    const int decisions = m->param.svm_type >= ONE_CLASS ? 1 : pairs;
    std::vector<double> values(decisions), predictions, decision_values, probabilities;
    for (int i = 0; i < prob.l; ++i) {
        predictions.push_back(svm_predict_values(m, prob.x[i], values.data()));
        decision_values.insert(decision_values.end(), values.begin(), values.end());
        if (svm_check_probability_model(m)) {
            std::vector<double> estimates(m->nr_class, 0.0);
            probabilities.push_back(svm_predict_probability(m, prob.x[i], estimates.data()));
            if (m->param.svm_type <= ONE_CLASS)
                probabilities.insert(probabilities.end(), estimates.begin(), estimates.end());
        }
    }
    fprintf(out, "],\"decision_values\":["); first = true;
    for (double x : decision_values) number(out, x, first);
    fprintf(out, "],\"plain_predictions\":["); first = true;
    for (double x : predictions) number(out, x, first);
    fprintf(out, "],\"probabilities\":["); first = true;
    for (double x : probabilities) number(out, x, first);
    fprintf(out, "]}\n");
    return fclose(out);
}
int main(int argc, char **argv) { return upstream_main(argc, argv); }
