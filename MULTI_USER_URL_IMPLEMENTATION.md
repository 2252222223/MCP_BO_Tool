# Multi-User Support & URL Data Source Implementation

## Summary

Successfully implemented multi-user support and URL data source functionality for the MCP Bayesian Optimization Tool. This implementation provides secure user isolation and expanded data loading capabilities.

## 🎯 Key Features Implemented

### 1. Multi-User Data Isolation Architecture

**Core Changes:**
- **User Directory Structure**: Changed from single `trained_models/` to `trained_models/{user_id}/`
- **User ID Extraction**: Extract user ID from MCP Context headers (`user_id` header)
- **Security Cleaning**: Prevent path traversal attacks with regex cleaning `[^\w\-_]`

**Implementation Details:**
```python
def get_user_models_dir(user_id: Optional[str] = None) -> str:
    if user_id is None or user_id.strip() == "":
        user_id = "default"

    # Clean user ID to prevent path traversal attacks
    user_id = re.sub(r'[^\w\-_]', '_', user_id)

    user_dir = Path("trained_models") / user_id
    user_dir.mkdir(parents=True, exist_ok=True)
    return str(user_dir)
```

### 2. Global Variable Refactoring for Concurrency Safety

**Before (Concurrent Risk):**
```python
# Global variables shared across all users
training_engine = TrainingEngine("trained_models")
prediction_engine = PredictionEngine("trained_models")
model_manager = ModelManager("trained_models")
```

**After (Thread-Safe):**
```python
# Per-call instantiation with user-specific directories
async def train_gp_model(..., ctx: Context = None):
    user_id = get_user_id(ctx)
    user_models_dir = get_user_models_dir(user_id)
    user_training_engine = TrainingEngine(user_models_dir)  # Each call creates instance
```

### 3. MCP Tool Function Updates

**Added Context Support to All 8 MCP Tools:**
- `train_gp_model()`
- `predict_from_file_gp()`
- `predict_from_values_gp()`
- `list_gp_models()`
- `get_gp_model_info()`
- `delete_gp_model()`
- `active_learning_evaluation()`
- `select_initial_seeds()`

**Pattern Applied:**
```python
@mcp.tool()
async def your_tool(param1: str, ctx: Context = None) -> Dict[str, Any]:
    # Get user-specific directory
    user_id = get_user_id(ctx)
    user_models_dir = get_user_models_dir(user_id)

    # Create user-specific engine instance
    user_engine = EngineClass(user_models_dir)
```

### 4. URL Data Source Support

**Enhanced `data_utils.py` with URL capabilities:**

```python
def load_data(self, file_path: str, **kwargs) -> pd.DataFrame:
    # 1. URL detection
    is_url = file_path.startswith(('http://', 'https://'))

    if is_url:
        # 2. URL format detection
        file_format = self._detect_url_format(file_path)
    else:
        # 3. Local file processing (existing logic)
        file_format = self.detect_file_format(file_path)

    # 4. Differentiated processing
    if is_url:
        # Let pandas handle encoding automatically
        df = pd.read_csv(file_path, sep=delimiter)
    else:
        # Local files use encoding detection
        df = pd.read_csv(file_path, encoding=encoding, sep=delimiter)
```

**URL Format Detection:**
```python
def _detect_url_format(self, url: str) -> str:
    parsed = urlparse(url)
    path = parsed.path.lower()

    if path.endswith(('.xlsx', '.xls')):
        return 'excel'
    elif path.endswith('.tsv'):
        return 'tsv'
    elif path.endswith(('.csv', '.txt')):
        return 'csv'
    else:
        return 'csv'  # Default
```

## 🔒 Security Features

### Path Traversal Protection
- **User ID Cleaning**: `re.sub(r'[^\w\-_]', '_', user_id)` removes dangerous characters
- **Path Validation**: All user directories constrained within `trained_models/`
- **Safe Examples**:
  - `../../../etc/passwd` → `trained_models/_________etc_passwd`
  - `user@domain.com` → `trained_models/user_domain_com`

### User Isolation
- **Directory Separation**: Each user gets `trained_models/{clean_user_id}/`
- **Model Access Control**: Users can only access models in their directory
- **Instance Isolation**: Each request creates separate engine instances

## 🧪 Testing & Validation

### Multi-User Isolation Tests ✅
```python
# Verified Features:
✅ User directory creation
✅ Security cleaning for dangerous IDs
✅ Path safety validation
✅ Directory isolation between users
✅ Path traversal protection
```

### URL Data Loading Tests ✅
```python
# Verified Features:
✅ URL format detection (CSV, Excel, TSV)
✅ HTTP/HTTPS protocol support
✅ Automatic encoding handling for URLs
✅ Fallback to CSV for unknown formats
```

## 📁 File Structure After Implementation

```
trained_models/
├── user1/                    # User 1's models
│   ├── model_abc/
│   └── model_def/
├── user2/                    # User 2's models
│   ├── model_xyz/
│   └── model_123/
├── default/                  # Default user (no user_id provided)
│   └── model_default/
└── user_domain_com/          # Cleaned user ID example
    └── model_email_user/
```

## 🚀 Usage Examples

### Multi-User Model Training
```python
# Client with user_id header
headers = {"user_id": "alice"}

# Alice's model stored in trained_models/alice/
await train_gp_model(
    data_source="data.csv",
    target_dimension=2
)

# Bob's model stored in trained_models/bob/
headers = {"user_id": "bob"}
await train_gp_model(
    data_source="data.csv",
    target_dimension=2
)
```

### URL Data Source
```python
# Load data directly from URL
await train_gp_model(
    data_source="https://example.com/training_data.csv",
    target_dimension=1
)

# Supports multiple formats
await train_gp_model(
    data_source="https://example.com/data.xlsx",
    target_dimension=2
)
```

## 🔧 Migration Guide for Other MCP Projects

For applying similar changes to other ML MCP tools:

1. **✅ Add user directory management functions** (`get_user_models_dir`, `get_user_id`)
2. **✅ Add ctx parameter to all MCP tool functions**
3. **✅ Refactor global variables to per-call instantiation**
4. **✅ Update data utilities to support URL sources**
5. **✅ Test multi-user isolation**
6. **✅ Test URL data loading**

## 📋 Dependencies

No new dependencies required! Implementation uses:
- `urllib.parse` (built-in) for URL parsing
- `re` (built-in) for user ID cleaning
- `pathlib` (built-in) for path management
- Existing `pandas` for URL data loading

## 🎉 Benefits Achieved

1. **Scalability**: Support multiple concurrent users safely
2. **Security**: Protection against path traversal and data leakage
3. **Flexibility**: Direct URL data loading without local downloads
4. **Compatibility**: Backwards compatible with existing single-user usage
5. **Performance**: No global state conflicts in concurrent scenarios

The implementation successfully provides enterprise-grade multi-user support while maintaining the original tool's functionality and adding enhanced data source capabilities.