# Contributing to FastAgentic

Thank you for your interest in contributing to FastAgentic! This document provides guidelines and information for contributors.

## Development Setup

### Prerequisites

- Python 3.10+
- [uv](https://github.com/astral-sh/uv) package manager

### Getting Started

```bash
# Clone the repository
git clone https://github.com/neul-labs/fastagentic.git
cd fastagentic

# Install dependencies
uv sync --extra dev

# Run tests to verify setup
uv run pytest tests/ -v
```

## Development Workflow

### Code Style

We use the following tools for code quality:

- **ruff** - Linting and formatting
- **mypy** - Type checking
- **pytest** - Testing

```bash
# Run linting
uv run ruff check src/

# Auto-fix lint issues
uv run ruff check src/ --fix

# Format code
uv run ruff format src/

# Type checking
uv run mypy src/fastagentic --ignore-missing-imports

# Run tests
uv run pytest tests/ -v

# Run tests with coverage
uv run pytest tests/ --cov=src/fastagentic --cov-report=html
```

### Pre-commit Hooks

We recommend setting up pre-commit hooks:

```bash
uv run pre-commit install
```

## Making Changes

### 1. Create a Branch

```bash
git checkout -b feature/your-feature-name
# or
git checkout -b fix/your-bug-fix
```

### 2. Make Your Changes

- Follow the existing code style
- Add type hints to all functions
- Write docstrings for public APIs
- Add tests for new functionality

### 3. Test Your Changes

```bash
# Run all tests
uv run pytest tests/ -v

# Run specific test file
uv run pytest tests/test_your_module.py -v

# Run with coverage
uv run pytest tests/ --cov=src/fastagentic
```

### 4. Submit a Pull Request

- Ensure all tests pass
- Ensure linting passes
- Write a clear PR description
- Reference any related issues

## Project Structure

```
fastagentic/
├── src/fastagentic/       # Main source code
│   ├── adapters/          # Framework adapters
│   ├── cli/               # CLI commands
│   ├── protocols/         # MCP, A2A protocols
│   ├── integrations/      # Third-party integrations
│   └── ...                # Core modules
├── tests/                 # Test suite
├── docs/                  # Documentation
├── examples/              # Example applications
└── templates/             # Project templates
```

## Adding New Features

### Adding a New Adapter

1. Create `src/fastagentic/adapters/your_adapter.py`
2. Implement the `BaseAdapter` interface
3. Add to `src/fastagentic/adapters/__init__.py`
4. Add tests in `tests/test_adapters_your_adapter.py`
5. Add documentation in `docs/adapters/your_adapter.md`

### Adding a New Integration

1. Create `src/fastagentic/integrations/your_integration.py`
2. Implement the hook or provider interface
3. Add to `src/fastagentic/integrations/__init__.py`
4. Add tests and documentation

### Adding CLI Commands

1. Edit `src/fastagentic/cli/main.py`
2. Add command with `@app.command()` decorator
3. Update `docs/cli-reference.md`

## Testing Guidelines

### Test Structure

- Place tests in `tests/` directory
- Name test files `test_<module>.py`
- Use descriptive test function names

### Test Categories

- **Unit tests** - Test individual functions/classes
- **Integration tests** - Test component interactions
- **Fuzzing tests** - Property-based testing (in `tests/fuzzing/`)
- **Mutation tests** - Mutation testing (in `tests/mutation/`)

### Running Advanced Tests

```bash
# Install testing dependencies
uv sync --extra testing

# Run fuzzing tests
uv run pytest tests/fuzzing/ -v

# Run mutation tests
uv run mutmut run --paths-to-mutate=src/fastagentic/policy/
```

## Documentation

- Use Markdown for documentation
- Place docs in the `docs/` directory
- Update `docs/index.md` for new pages
- Include code examples where appropriate

## Code Review Process

1. All changes require a pull request
2. PRs need at least one approval
3. CI checks must pass
4. Maintain test coverage

## Reporting Issues

When reporting issues, please include:

- Python version
- FastAgentic version
- Minimal reproduction steps
- Error messages/stack traces
- Expected vs actual behavior

## Code of Conduct

- Be respectful and inclusive
- Focus on constructive feedback
- Help others learn and grow

## Finding something to work on

Open work for this project is on the Neul Labs public roadmap board: https://github.com/orgs/neul-labs/projects/1 (filter by the `fastagentic` repository). Each item has a priority (P0 to P2) and a size (S is under two hours, M is about a day, L is several days).

- `good first issue`: small and self-contained, a good way to learn the codebase
- `help wanted`: the maintainers would welcome a contribution
- `agent-ready`: names the files involved and has "Done when" criteria, so it suits a coding agent

**Browse open starter issues:** [good first issues](https://github.com/neul-labs/fastagentic/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) · [help wanted](https://github.com/neul-labs/fastagentic/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22) · [agent-ready](https://github.com/neul-labs/fastagentic/issues?q=is%3Aissue+is%3Aopen+label%3Aagent-ready). Issues also carry a track label (`track: agent-frameworks`, `track: docs-and-content`) if you want to stay in one area.

### Claiming an issue

1. Comment **"I'd like to take this"** on the issue. If nobody else has claimed it, it is yours.
2. If there is no PR or update from you within **7 days**, the issue is released and someone else may take it. Comment again if you need more time.
3. One issue per pull request. Link it with `Fixes #N`.

### What to expect on a pull request

- A maintainer review, usually within a few days. Small PRs that follow the issue's **Done when** list are merged fastest.
- CI must pass (ruff, ruff format, pytest on Python 3.10 to 3.12).
- Merged contributors are credited in the release notes, and merged PRs count towards your profile on [neul-labs/talent](https://github.com/neul-labs/talent). Ask questions in this repository's [Q&A discussions](https://github.com/neul-labs/fastagentic/discussions/categories/q-a).

If you'd like ongoing guidance while you contribute, see the [Open Source Mentorship Programme](https://github.com/orgs/neul-labs/discussions/1). The organization-wide [contributing guide](https://github.com/neul-labs/.github/blob/main/CONTRIBUTING.md) and [code of conduct](https://github.com/neul-labs/.github/blob/main/CODE_OF_CONDUCT.md) also apply.

## Releasing

Maintainers only. Add the release's entries under a new `## [X.Y.Z] - YYYY-MM-DD` heading in `CHANGELOG.md`, bump `version` in `pyproject.toml`, and merge that to `main`.
CI then tags the commit `vX.Y.Z` and starts the release workflow; you can also tag and push it yourself (`git tag vX.Y.Z && git push origin vX.Y.Z`).
The release workflow publishes to PyPI and creates the GitHub Release with that `CHANGELOG.md` section as its notes. It stops before publishing if `CHANGELOG.md` has no section for the tag.

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

## Questions?

- Open a GitHub issue for questions
- Check existing documentation in `docs/`
- Review existing examples in `examples/`

Thank you for contributing to FastAgentic!
