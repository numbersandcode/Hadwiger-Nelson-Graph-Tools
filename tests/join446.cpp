// Join binary LRAT refutations of F with appended unit assumptions.
// Each derived clause D under path P becomes D or (not P). Under its
// negation all assumptions hold, so the unit-clause hints can be dropped.
// An external checker must verify the resulting proof against F alone.

#include <array>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Path = std::vector<int>;

static void require(bool ok, const std::string &reason) {
    if (!ok)
        throw std::runtime_error(reason);
}

static unsigned positive(const std::string &text) {
    unsigned value = 0;
    const auto *end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    require(result.ec == std::errc{} && result.ptr == end && value > 0 && value <= INT32_MAX,
            "expected a positive 32-bit integer");
    return value;
}

static std::vector<Path> read_paths(const fs::path &file, unsigned variables) {
    std::ifstream in(file);
    require(in.is_open(), "cannot read cases.icnf");
    std::vector<Path> paths;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream row(line);
        std::string tag;
        require((row >> tag) && tag == "a", "expected a decision path");
        Path path;
        int lit;
        while (true) {
            require(bool(row >> lit), "missing path terminator");
            if (!lit)
                break;
            require(lit >= -int(variables) && lit <= int(variables), "literal out of range");
            for (int other : path)
                require(other != lit && other != -lit, "repeated path variable");
            path.push_back(lit);
        }
        require(!(row >> tag), "trailing path data");
        paths.push_back(std::move(path));
    }
    require(in.eof() && !in.bad() && !paths.empty(), "incomplete partition");
    return paths;
}

// Binary LRAT integers store the sign in bit zero, in groups of seven bits.
class Reader {
    std::ifstream in;
    std::array<unsigned char, 65536> buffer{};
    size_t pos = 0, count = 0;

  public:
    explicit Reader(const fs::path &file) : in(file, std::ios::binary) {
        if (!in)
            throw std::runtime_error("cannot open " + file.string());
    }

    int byte() {
        if (pos == count) {
            in.read(reinterpret_cast<char *>(buffer.data()), buffer.size());
            if (in.bad())
                throw std::runtime_error("fragment read failed");
            count = static_cast<size_t>(in.gcount());
            pos = 0;
            if (!count)
                return -1;
        }
        return buffer[pos++];
    }

    int number() {
        uint32_t code = 0;
        for (int shift = 0; shift <= 28; shift += 7) {
            int next = byte();
            if (next < 0 || (shift == 28 && next >= 16))
                throw std::runtime_error("truncated or oversized LRAT integer");
            code |= uint32_t(next & 127) << shift;
            if (next < 128) {
                if (code == 1)
                    throw std::runtime_error("invalid LRAT zero");
                return code & 1 ? -int(code >> 1) : int(code >> 1);
            }
        }
        throw std::runtime_error("invalid LRAT integer");
    }
};

class Writer {
    std::ofstream out;
    std::array<unsigned char, 65536> buffer{};
    size_t pos = 0;
    int last;

    void flush() {
        out.write(reinterpret_cast<const char *>(buffer.data()), pos);
        pos = 0;
    }

  public:
    Writer(const fs::path &file, int base) : last(base) {
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(file, std::ios::binary);
    }

    void byte(unsigned char x) {
        if (pos == buffer.size())
            flush();
        buffer[pos++] = x;
    }

    void number(int x) {
        uint32_t u = uint32_t(x < 0 ? -x : x) * 2 + uint32_t(x < 0);
        while (u > 127) {
            byte(static_cast<unsigned char>(128 | (u & 127)));
            u >>= 7;
        }
        byte(static_cast<unsigned char>(u));
    }

    int begin_clause(const Path &path) {
        if (last == INT32_MAX)
            throw std::runtime_error("too many clauses");
        byte('a');
        number(++last);
        for (int lit : path)
            number(-lit);
        return last;
    }

    void finish() {
        flush();
        out.close();
    }
};

// Trimmed fragments number additions consecutively after the input clauses.
// Keep all clauses of F available for later cases, even when a fragment
// deletes some of them. Only its local learned clauses may be released.
static int lift(Reader &in, Writer &out, const Path &path, int base, int variables) {
    require(path.size() < size_t(INT32_MAX - base), "too many unit clauses");
    const int offset = base + int(path.size());
    int local = offset;
    int first = 0;
    int empty = 0;
    for (int kind; (kind = in.byte()) >= 0;) {
        if (kind == 'd') {
            bool emitting = false;
            for (int ref; (ref = in.number()) != 0;) {
                if (ref < 1 || ref > local)
                    throw std::runtime_error("invalid deletion");
                if (ref <= offset)
                    continue;
                int id = first + (ref - offset - 1);
                if (id == empty)
                    continue;
                if (!emitting)
                    out.byte('d');
                emitting = true;
                out.number(id);
            }
            if (emitting)
                out.number(0);
            continue;
        }
        require(kind == 'a' && !empty, "expected a binary addition before the empty clause");
        require(local < INT32_MAX && in.number() == ++local, "nonconsecutive fragment IDs");
        int id = out.begin_clause(path);
        if (!first)
            first = id;
        int lit = in.number();
        if (!lit)
            empty = id;
        for (; lit; lit = in.number()) {
            if (lit < -variables || lit > variables)
                throw std::runtime_error("literal out of range");
            out.number(lit);
        }
        out.number(0);
        for (int hint; (hint = in.number()) != 0;) {
            if (hint < 1 || hint >= local)
                throw std::runtime_error("expected a preceding RUP hint");
            if (hint <= base)
                out.number(hint);
            else if (hint > offset)
                out.number(first + (hint - offset - 1));
        }
        out.number(0);
    }
    require(empty != 0, "missing empty clause in fragment");
    return empty;
}

struct Branch {
    Path path;
    int clause;
};

static void combine(Writer &out, std::vector<Branch> &stack, Path path, int clause) {
    // A left child excludes P and -x. Its right sibling excludes P and x.
    // Under P their clauses force x and -x, excluding P itself.
    while (!path.empty() && path.back() > 0) {
        path.back() = -path.back();
        require(!stack.empty() && stack.back().path == path, "missing opposite branch");
        path.pop_back();
        const int parent = out.begin_clause(path);
        out.number(0);
        out.number(stack.back().clause);
        out.number(clause);
        out.number(0);
        stack.pop_back();
        clause = parent;
    }
    stack.push_back({std::move(path), clause});
}

static void join(const fs::path &folder) {
    std::ifstream formula(folder / "four.cnf");
    std::string p, format, n, m;
    require((formula >> p >> format >> n >> m) && p == "p" && format == "cnf",
            "missing DIMACS header");
    const int variables = int(positive(n)), base = int(positive(m));
    const auto paths = read_paths(folder / "cases.icnf", variables);
    const auto tmp = folder / "four.lrat.part";
    const auto dest = folder / "four.lrat";
    require(!fs::exists(tmp) && !fs::exists(dest), "choose a fresh proof destination");
    Writer out(tmp, base);
    std::vector<Branch> stack;
    for (size_t i = 0; i < paths.size(); ++i) {
        std::ostringstream name;
        name << "case-" << std::setfill('0') << std::setw(4) << i + 1 << ".lrat";
        Reader in(folder / "fragments" / name.str());
        const int clause = lift(in, out, paths[i], base, variables);
        combine(out, stack, paths[i], clause);
        if ((i + 1) % 500 == 0)
            std::cout << "Joined " << i + 1 << " cases" << std::endl;
    }
    require(stack.size() == 1 && stack.front().path.empty(), "incomplete decision tree");
    out.finish();
    fs::rename(tmp, dest);
    std::cout << "Joined " << paths.size() << " cases. Final clause ID " << stack.front().clause
              << ". Check four.lrat against four.cnf.\n";
}

int main(int argc, char **argv) {
    try {
        require(argc == 2, "usage: join446 DIRECTORY");
        join(argv[1]);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "Cannot join proofs. " << error.what() << '\n';
        return 1;
    }
}
