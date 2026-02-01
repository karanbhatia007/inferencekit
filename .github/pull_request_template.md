---
name: Pull Request Template
description: Template for submitting pull requests
labels: ["needs-review"]
body:
  - type: markdown
    attributes:
      value: |
        Thanks for contributing to InferenceKit!

        Please fill out the following sections to help us review your pull request.
  - type: textarea
    id: description
    attributes:
      label: Description
      description: Describe the changes in this pull request.
      placeholder: |
        This pull request adds support for Google AI Studio models to InferenceKit.
    validations:
      required: true
  - type: textarea
    id: motivation
    attributes:
      label: Motivation
      description: Why is this change necessary?
      placeholder: |
        Many users want to use Google's Gemini models, and it would be valuable to have them integrated with InferenceKit's existing features.
    validations:
      required: true
  - type: textarea
    id: changes
    attributes:
      label: Changes
      description: Describe the changes you made in detail.
      placeholder: |
        - Added GoogleProvider class
        - Implemented Gemini model support
        - Added integration tests
        - Updated documentation
    validations:
      required: true
  - type: textarea
    id: testing
    attributes:
      label: Testing
      description: Describe how you tested these changes.
      placeholder: |
        - Added unit tests for GoogleProvider
        - Added integration tests
        - Manually tested with actual Google AI Studio API
    validations:
      required: true
  - type: textarea
    id: breaking-changes
    attributes:
      label: Breaking Changes
      description: Does this pull request introduce any breaking changes?
      placeholder: |
        No breaking changes. This is a new feature that doesn't affect existing functionality.
    validations:
      required: false
  - type: textarea
    id: checklist
    attributes:
      label: Checklist
      description: Please confirm the following:
      render: markdown
      value: |
        - [ ] I have read the [contribution guidelines](CONTRIBUTING.md).
        - [ ] I have added tests for new functionality.
        - [ ] All tests pass locally.
        - [ ] I have updated the documentation if necessary.
        - [ ] I have formatted the code with black and isort.
        - [ ] I have run mypy for type checking.
        - [ ] I have added myself to the AUTHORS file if this is my first contribution.
    validations:
      required: false
  - type: input
    id: issue-reference
    attributes:
      label: Issue Reference
      description: If this PR addresses an issue, please reference it here.
      placeholder: Fixes #123
    validations:
      required: false
  - type: checkboxes
    id: terms
    attributes:
      label: Code of Conduct
      options:
        - label: I agree to follow this project's Code of Conduct
          required: true