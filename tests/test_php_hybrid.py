"""
Test suite for PHP tree-sitter extraction in hybrid_extractor.py.

Run with:
    pytest tests/test_php_hybrid.py -v
"""

import pytest
from pathlib import Path
import tempfile
import os

# Skip all tests if tree-sitter-php is not available
pytest.importorskip("tree_sitter_php")

from tldr.hybrid_extractor import HybridExtractor, TREE_SITTER_PHP_AVAILABLE


# Test PHP source code
PHP_TEST_CODE = '''<?php

namespace App\\Controllers;

use App\\Models\\User;
use Illuminate\\Http\\Request;

interface Authenticatable {
    public function authenticate(): bool;
    public function getCredentials(): array;
}

trait Auditable {
    public function logAction(string $action): void {
        // log the action
    }
}

class UserController implements Authenticatable {
    use Auditable;

    protected User $user;

    public function __construct(User $user) {
        $this->user = $user;
    }

    public function authenticate(): bool {
        return $this->validateUser();
    }

    public function getCredentials(): array {
        return ['username' => $this->user->name];
    }

    public function login(Request $request): Response {
        return $this->processLogin($request);
    }

    private function processLogin(Request $request): Response {
        $this->logAction('login');
        return new Response();
    }

    private function validateUser(): bool {
        return true;
    }
}

function helperFunction(string $input): string {
    return strtoupper($input);
}

function anotherHelper(int|string $value): int|string {
    return $value;
}
'''


@pytest.fixture
def php_file():
    """Create a temporary PHP file for testing."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.php', delete=False) as f:
        f.write(PHP_TEST_CODE)
        f.flush()
        yield Path(f.name)
    os.unlink(f.name)


@pytest.fixture
def extractor():
    """Create a HybridExtractor instance."""
    return HybridExtractor()


class TestPHPExtraction:
    """Test PHP code extraction."""

    def test_tree_sitter_php_available(self):
        """tree-sitter-php should be available."""
        assert TREE_SITTER_PHP_AVAILABLE

    def test_extracts_classes(self, extractor, php_file):
        """Should extract class declarations."""
        info = extractor.extract(php_file)
        class_names = [c.name for c in info.classes]
        assert "UserController" in class_names

    def test_extracts_interfaces(self, extractor, php_file):
        """Should extract interface declarations with correct kind."""
        info = extractor.extract(php_file)
        interfaces = [c for c in info.classes if c.kind == "interface"]
        assert len(interfaces) == 1
        assert interfaces[0].name == "Authenticatable"

    def test_extracts_traits(self, extractor, php_file):
        """Should extract trait declarations with correct kind."""
        info = extractor.extract(php_file)
        traits = [c for c in info.classes if c.kind == "trait"]
        assert len(traits) == 1
        assert traits[0].name == "Auditable"

    def test_extracts_class_methods(self, extractor, php_file):
        """Should extract methods from classes."""
        info = extractor.extract(php_file)
        user_controller = next(c for c in info.classes if c.name == "UserController")
        method_names = [m.name for m in user_controller.methods]
        assert "__construct" in method_names
        assert "authenticate" in method_names
        assert "login" in method_names
        assert "processLogin" in method_names

    def test_extracts_standalone_functions(self, extractor, php_file):
        """Should extract standalone functions."""
        info = extractor.extract(php_file)
        func_names = [f.name for f in info.functions]
        assert "helperFunction" in func_names
        assert "anotherHelper" in func_names

    def test_extracts_imports(self, extractor, php_file):
        """Should extract use statements as imports."""
        info = extractor.extract(php_file)
        import_modules = [i.module for i in info.imports]
        assert "App\\Models\\User" in import_modules
        assert "Illuminate\\Http\\Request" in import_modules

    def test_imports_use_correct_format(self, extractor, php_file):
        """PHP imports should use is_from=False to render as 'import X' not 'from X import'."""
        info = extractor.extract(php_file)
        for imp in info.imports:
            assert imp.is_from is False, "PHP use statements should have is_from=False"
            assert imp.statement().startswith("import "), f"Expected 'import X', got '{imp.statement()}'"

    def test_method_signatures_use_function_keyword(self, extractor, php_file):
        """PHP methods should use 'function' keyword in signatures."""
        info = extractor.extract(php_file)
        user_controller = next(c for c in info.classes if c.name == "UserController")
        login_method = next(m for m in user_controller.methods if m.name == "login")
        assert login_method.signature().startswith("function ")
        assert "function login(" in login_method.signature()

    def test_return_types_extracted(self, extractor, php_file):
        """Should extract return types correctly."""
        info = extractor.extract(php_file)
        user_controller = next(c for c in info.classes if c.name == "UserController")
        auth_method = next(m for m in user_controller.methods if m.name == "authenticate")
        assert auth_method.return_type == "bool"

    def test_union_return_types(self, extractor, php_file):
        """Should extract union return types."""
        info = extractor.extract(php_file)
        helper = next(f for f in info.functions if f.name == "anotherHelper")
        assert helper.return_type == "int|string"

    def test_parameters_extracted(self, extractor, php_file):
        """Should extract function parameters."""
        info = extractor.extract(php_file)
        helper = next(f for f in info.functions if f.name == "helperFunction")
        assert len(helper.params) == 1
        assert "string $input" in helper.params[0]

    def test_class_bases_extracted(self, extractor, php_file):
        """Should extract class implements/extends."""
        info = extractor.extract(php_file)
        user_controller = next(c for c in info.classes if c.name == "UserController")
        assert "Authenticatable" in user_controller.bases

    def test_interface_signature(self, extractor, php_file):
        """Interface signature should use 'interface' keyword."""
        info = extractor.extract(php_file)
        auth_interface = next(c for c in info.classes if c.name == "Authenticatable")
        assert auth_interface.signature() == "interface Authenticatable"

    def test_trait_signature(self, extractor, php_file):
        """Trait signature should use 'trait' keyword."""
        info = extractor.extract(php_file)
        auditable_trait = next(c for c in info.classes if c.name == "Auditable")
        assert auditable_trait.signature() == "trait Auditable"


class TestPHPCallGraph:
    """Test PHP call graph extraction."""

    def test_call_graph_not_empty(self, extractor, php_file):
        """Call graph should contain entries."""
        info = extractor.extract(php_file)
        assert len(info.call_graph.calls) > 0

    def test_method_calls_within_class(self, extractor, php_file):
        """Should track method calls within a class."""
        info = extractor.extract(php_file)
        # login calls processLogin
        assert "UserController.login" in info.call_graph.calls
        callees = info.call_graph.calls["UserController.login"]
        # Should find processLogin (either qualified or unqualified)
        assert any("processLogin" in c for c in callees)

    def test_called_by_tracking(self, extractor, php_file):
        """Should track reverse call graph (called_by)."""
        info = extractor.extract(php_file)
        # processLogin should be called by login
        called_by_keys = list(info.call_graph.called_by.keys())
        assert len(called_by_keys) > 0


class TestPHPLanguageField:
    """Test that PHP extractions have correct language field."""

    def test_function_language_field(self, extractor, php_file):
        """Functions should have language='php'."""
        info = extractor.extract(php_file)
        for func in info.functions:
            assert func.language == "php"

    def test_method_language_field(self, extractor, php_file):
        """Methods should have language='php'."""
        info = extractor.extract(php_file)
        for cls in info.classes:
            for method in cls.methods:
                assert method.language == "php"

    def test_module_language_field(self, extractor, php_file):
        """Module info should have language='php'."""
        info = extractor.extract(php_file)
        assert info.language == "php"
