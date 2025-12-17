# Semantic Release & PR Title Format

> ⚠️ **Important**: Your PR title must follow [Conventional Commits](https://www.conventionalcommits.org/) format.
> The title is validated by CI and used to automatically determine version bumps.

**Format**: `<type>(<optional scope>): <description>`

## Version Bump Types

| Type | Description | Version Bump |
|------|-------------|--------------|
| `feat` | A new feature | **Minor** (0.1.x → 0.2.0) |
| `fix` | A bug fix | Patch (0.1.1 → 0.1.2) |
| `perf` | Performance improvement | Patch |
| `refactor` | Code refactoring (no behavior change) | Patch |
| `docs` | Documentation only changes | Patch |
| `style` | Code style changes (formatting, etc.) | Patch |
| `test` | Adding or updating tests | Patch |
| `build` | Build system or dependencies | Patch |
| `ci` | CI configuration changes | Patch |
| `chore` | Other changes (maintenance, etc.) | Patch |
| `revert` | Reverting a previous commit | Depends on reverted commit |

## Breaking Changes

Add `!` after the type for breaking changes: `feat!: remove deprecated API`

## Examples

- `feat: add time series interpolation method`
- `fix(io): resolve file parsing error for NetCDF files`
- `docs: update machine learning tutorial`
- `refactor(timeseries): simplify data validation logic`
- `feat!: change TimeseriesData constructor signature`
