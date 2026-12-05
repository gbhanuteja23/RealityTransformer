#include "editor/StageFileDialog.h"

#include <imgui.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>

namespace RealityTransformer {

namespace {

bool EndsWithUsda(const std::string& name) {
    if (name.size() < 5) {
        return false;
    }
    std::string ext = name.substr(name.size() - 5);
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return ext == ".usda";
}

} // namespace

void StageFileDialog::SetBookmarks(
    std::filesystem::path stagesDir,
    std::filesystem::path examplesDir,
    std::filesystem::path projectRoot)
{
    m_StagesDir = std::move(stagesDir);
    m_ExamplesDir = std::move(examplesDir);
    m_ProjectRoot = std::move(projectRoot);
}

void StageFileDialog::OpenForLoad(const std::filesystem::path& initialDir) {
    m_Mode = StageDialogMode::OpenUsda;
    m_OpenPopupPending = true;
    m_ErrorBanner.clear();
    m_SelectedRow = -1;
    m_FileNameBuf[0] = '\0';

    std::error_code ec;
    if (!initialDir.empty() && std::filesystem::is_directory(initialDir, ec)) {
        m_CurrentDir = initialDir;
    } else if (!m_StagesDir.empty() && std::filesystem::is_directory(m_StagesDir, ec)) {
        m_CurrentDir = m_StagesDir;
    } else {
        m_CurrentDir = std::filesystem::current_path(ec);
    }
    RefreshDirectoryEntries();
}

void StageFileDialog::OpenForSave(const std::filesystem::path& initialDir, const std::string& defaultFileName) {
    m_Mode = StageDialogMode::SaveUsda;
    m_OpenPopupPending = true;
    m_ErrorBanner.clear();
    m_SelectedRow = -1;
    std::snprintf(m_FileNameBuf, sizeof(m_FileNameBuf), "%s", defaultFileName.c_str());

    std::error_code ec;
    if (!initialDir.empty() && std::filesystem::is_directory(initialDir, ec)) {
        m_CurrentDir = initialDir;
    } else if (!m_StagesDir.empty() && std::filesystem::is_directory(m_StagesDir, ec)) {
        m_CurrentDir = m_StagesDir;
    } else {
        m_CurrentDir = std::filesystem::current_path(ec);
    }
    RefreshDirectoryEntries();
}

void StageFileDialog::RefreshDirectoryEntries() {
    m_Entries.clear();
    m_SelectedRow = -1;
    std::error_code ec;
    if (!std::filesystem::is_directory(m_CurrentDir, ec)) {
        m_CurrentDir = std::filesystem::current_path(ec);
    }
    std::snprintf(m_DirPathBuf, sizeof(m_DirPathBuf), "%s", m_CurrentDir.string().c_str());

    for (const auto& item : std::filesystem::directory_iterator(m_CurrentDir, ec)) {
        if (ec) {
            break;
        }
        Entry e;
        e.fullPath = item.path();
        e.name = item.path().filename().string();
        if (e.name.empty() || e.name[0] == '.') {
            continue;
        }
        std::error_code itemEc;
        e.isDirectory = item.is_directory(itemEc);
        if (!e.isDirectory && !EndsWithUsda(e.name)) {
            continue;
        }
        if (!e.isDirectory) {
            e.sizeBytes = item.file_size(itemEc);
        }
        m_Entries.push_back(std::move(e));
    }

    std::sort(m_Entries.begin(), m_Entries.end(), [](const Entry& a, const Entry& b) {
        if (a.isDirectory != b.isDirectory) {
            return a.isDirectory;
        }
        return a.name < b.name;
    });
}

bool StageFileDialog::OnImGuiRender(std::filesystem::path& outSelectedPath, StageDialogMode& outCompletedMode) {
    if (m_Mode == StageDialogMode::None) {
        return false;
    }

    const char* popupTitle = (m_Mode == StageDialogMode::OpenUsda)
        ? "Open OpenUSD Stage (.usda)##StageFileModal"
        : "Save / Export OpenUSD Stage (.usda)##StageFileModal";

    if (m_OpenPopupPending) {
        ImGui::OpenPopup(popupTitle);
        m_OpenPopupPending = false;
    }

    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(vp->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(std::min(920.0f, vp->WorkSize.x * 0.72f),
                                    std::min(620.0f, vp->WorkSize.y * 0.72f)),
                             ImGuiCond_Appearing);

    bool confirmed = false;
    bool openFlag = true;
    if (ImGui::BeginPopupModal(popupTitle, &openFlag, ImGuiWindowFlags_NoCollapse)) {
        std::error_code ec;

        // Bookmarks & Up navigation
        if (!m_StagesDir.empty() && std::filesystem::is_directory(m_StagesDir, ec)) {
            if (ImGui::Button("Stages")) {
                m_CurrentDir = m_StagesDir;
                RefreshDirectoryEntries();
            }
            ImGui::SameLine();
        }
        if (!m_ExamplesDir.empty() && std::filesystem::is_directory(m_ExamplesDir, ec)) {
            if (ImGui::Button("Examples")) {
                m_CurrentDir = m_ExamplesDir;
                RefreshDirectoryEntries();
            }
            ImGui::SameLine();
        }
        if (!m_ProjectRoot.empty() && std::filesystem::is_directory(m_ProjectRoot, ec)) {
            if (ImGui::Button("Project Root")) {
                m_CurrentDir = m_ProjectRoot;
                RefreshDirectoryEntries();
            }
            ImGui::SameLine();
        }
        if (m_CurrentDir.has_parent_path() && m_CurrentDir != m_CurrentDir.parent_path()) {
            if (ImGui::Button(".. (Up)")) {
                m_CurrentDir = m_CurrentDir.parent_path();
                RefreshDirectoryEntries();
            }
        }

        // Editable Directory Bar
        ImGui::SetNextItemWidth(-90.0f);
        if (ImGui::InputText("##DirBar", m_DirPathBuf, sizeof(m_DirPathBuf), ImGuiInputTextFlags_EnterReturnsTrue)) {
            const std::filesystem::path candidate(m_DirPathBuf);
            if (std::filesystem::is_directory(candidate, ec)) {
                m_CurrentDir = candidate;
                RefreshDirectoryEntries();
                m_ErrorBanner.clear();
            } else {
                m_ErrorBanner = "Directory not found: " + candidate.string();
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("Go", ImVec2(-1.0f, 0.0f))) {
            const std::filesystem::path candidate(m_DirPathBuf);
            if (std::filesystem::is_directory(candidate, ec)) {
                m_CurrentDir = candidate;
                RefreshDirectoryEntries();
                m_ErrorBanner.clear();
            } else {
                m_ErrorBanner = "Directory not found: " + candidate.string();
            }
        }

        ImGui::Separator();

        // Directory & .usda File Table
        const float footerReserve = ImGui::GetFrameHeightWithSpacing() * 3.2f;
        const float listH = std::max(160.0f, ImGui::GetContentRegionAvail().y - footerReserve);
        if (ImGui::BeginChild("StageFileList", ImVec2(0.0f, listH), ImGuiChildFlags_Borders)) {
            if (m_Entries.empty()) {
                ImGui::TextDisabled("No subfolders or .usda files in this directory.");
            }
            for (int i = 0; i < static_cast<int>(m_Entries.size()); ++i) {
                const Entry& e = m_Entries[static_cast<size_t>(i)];
                std::string label = e.isDirectory
                    ? ("[DIR]  " + e.name)
                    : ("[USDA] " + e.name + "  (" + std::to_string((e.sizeBytes + 1023u) / 1024u) + " KB)");
                const bool selected = (m_SelectedRow == i);
                if (ImGui::Selectable(label.c_str(), selected, ImGuiSelectableFlags_AllowDoubleClick)) {
                    m_SelectedRow = i;
                    m_ErrorBanner.clear();
                    if (!e.isDirectory) {
                        std::snprintf(m_FileNameBuf, sizeof(m_FileNameBuf), "%s", e.name.c_str());
                    }
                    if (ImGui::IsMouseDoubleClicked(0)) {
                        if (e.isDirectory) {
                            m_CurrentDir = e.fullPath;
                            RefreshDirectoryEntries();
                            break;
                        } else if (m_Mode == StageDialogMode::OpenUsda) {
                            outSelectedPath = e.fullPath;
                            outCompletedMode = m_Mode;
                            confirmed = true;
                        }
                    }
                }
            }
        }
        ImGui::EndChild();

        ImGui::Separator();

        // Filename input + Confirm / Cancel buttons
        ImGui::TextUnformatted("File:");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(-1.0f);
        const bool enterConfirm = ImGui::InputText(
            "##FileNameInput", m_FileNameBuf, sizeof(m_FileNameBuf), ImGuiInputTextFlags_EnterReturnsTrue);

        if (!m_ErrorBanner.empty()) {
            ImGui::TextColored(ImVec4(0.98f, 0.38f, 0.38f, 1.0f), "%s", m_ErrorBanner.c_str());
        }

        const char* actionLabel = (m_Mode == StageDialogMode::OpenUsda) ? "Open Stage" : "Save .usda";
        if (ImGui::Button(actionLabel, ImVec2(160.0f, 0.0f)) || enterConfirm) {
            std::string raw(m_FileNameBuf);
            if (raw.empty()) {
                m_ErrorBanner = "Please select or type a .usda filename.";
            } else {
                std::filesystem::path chosen(raw);
                if (chosen.is_relative()) {
                    chosen = m_CurrentDir / chosen;
                }
                if (m_Mode == StageDialogMode::SaveUsda && !EndsWithUsda(chosen.string())) {
                    chosen.replace_extension(".usda");
                }
                if (m_Mode == StageDialogMode::OpenUsda && !std::filesystem::is_regular_file(chosen, ec)) {
                    m_ErrorBanner = "File does not exist: " + chosen.string();
                } else {
                    outSelectedPath = chosen;
                    outCompletedMode = m_Mode;
                    confirmed = true;
                }
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel", ImVec2(120.0f, 0.0f))) {
            openFlag = false;
        }

        if (confirmed || !openFlag) {
            ImGui::CloseCurrentPopup();
            m_Mode = StageDialogMode::None;
        }
        ImGui::EndPopup();
    } else {
        m_Mode = StageDialogMode::None;
    }

    return confirmed;
}

} // namespace RealityTransformer
