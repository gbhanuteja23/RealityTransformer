#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace RealityTransformer {

enum class StageDialogMode : uint8_t {
    None = 0,
    OpenUsda = 1,
    SaveUsda = 2
};

class StageFileDialog {
public:
    StageFileDialog() = default;

    void SetBookmarks(
        std::filesystem::path stagesDir,
        std::filesystem::path examplesDir,
        std::filesystem::path projectRoot);

    void OpenForLoad(const std::filesystem::path& initialDir = {});
    void OpenForSave(const std::filesystem::path& initialDir = {}, const std::string& defaultFileName = "viewport_stage.usda");

    // Renders the modal when active. Returns true and populates outSelectedPath when user confirms.
    bool OnImGuiRender(std::filesystem::path& outSelectedPath, StageDialogMode& outCompletedMode);

    bool IsOpen() const noexcept { return m_Mode != StageDialogMode::None; }

private:
    void RefreshDirectoryEntries();

    struct Entry {
        std::string name;
        std::filesystem::path fullPath;
        bool isDirectory = false;
        uint64_t sizeBytes = 0;
    };

    StageDialogMode m_Mode = StageDialogMode::None;
    bool m_OpenPopupPending = false;
    std::filesystem::path m_CurrentDir;
    std::filesystem::path m_StagesDir;
    std::filesystem::path m_ExamplesDir;
    std::filesystem::path m_ProjectRoot;
    std::vector<Entry> m_Entries;
    int m_SelectedRow = -1;
    char m_FileNameBuf[512] = "viewport_stage.usda";
    char m_DirPathBuf[512] = "";
    std::string m_ErrorBanner;
};

} // namespace RealityTransformer
