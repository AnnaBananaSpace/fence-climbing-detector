#pragma once

#include <functional>

class QWidget;

enum class ToolPage { Home, Train, Quantize, Detect };

QWidget *makeHomePage(const std::function<void(ToolPage)> &openPage,
                      const std::function<void()> &openSingleImage);
