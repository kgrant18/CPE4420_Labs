/**************************************************************************
* File: sobel_filter.h
* 
* Description: Reads each frame of a 4K video @ 60Hz, converts it to
grayscale, then applies a Sobel edge-detection filter for edge detection
* 
* Author: Kevin Grant
*
* Revision history
* 
**************************************************************************/

#ifndef _SOBEL_FILTER_H
#define _SOBEL_FILTER_H

#include <opencv2/opencv.hpp>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <thread>
#include <chrono>
#include <cstdio>
#include <string> 
#include <cstdint>
#include <stdexcept>

struct RowBuffers {
    std::vector<uchar> prev, curr, next;    // one set per thread
    std::vector<int16_t> vs, vd;            // separable kernel: vertical sums for one row 
}; 

typedef void (*KernelFn)(const cv::Mat& frame, cv::Mat& out, RowBuffers& bufs, int startRow, int endRow);

struct Workspace {
    cv:: Mat out;                         // zeroes, allocated once
    std::vector<RowBuffers> threadBuffers;     // row buffers, allocated once
};

struct Pool;

// What each worker threads receives when it starts (name tag)
struct WorkerArgs {
    Pool* pool;
    int id; 
};

struct Pool {
    int numThreads;
    std::vector<pthread_t> threads;
    std::vector<WorkerArgs> args;
    pthread_barrier_t start;
    pthread_barrier_t done;
    const cv::Mat* frame; 
    Workspace* workspace;
    bool quit; 
    KernelFn kernel;
};

void initWorkspace(Workspace &workspace, int rows, int columns, int numThreads); 
void generateGrayImage(const cv::Mat& frame, cv::Mat& gray); 
void performSobelOperation(const cv::Mat& gray, cv::Mat& out); 
void performStreamingSobel(const cv::Mat& frame, cv::Mat& out, RowBuffers& bufs, int startRow, int endRow);
void assignWorkersForSobel(const cv::Mat& frame, Workspace& ws, int numThreads, KernelFn kernel); 
bool loadFrame(const std::string& file_path, cv::Mat& frame); 
std::uint64_t checksum(const cv::Mat& image); 
void startPool(Pool& pool, Workspace& workspace, int numThreads, KernelFn kernel);
void runPool(Pool& pool, const cv::Mat& frame); 
void stopPool(Pool& pool); 
void performSeparableSobel(const cv::Mat& frame, cv::Mat& out, RowBuffers& bufs, int startRow, int endRow); 
void performNeonSobel(const cv::Mat& frame, cv::Mat& out, RowBuffers& bufs, int startRow, int endRow);

#endif // _SOBEL_FILTER_H
