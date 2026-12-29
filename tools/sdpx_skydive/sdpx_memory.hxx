#pragma once

// Linux-only input for BootLab's single-node sampled generator. The name
// selects a local socket, never a network address or another process's /proc.
#ifdef __linux__
#include <archive.h>
#include <cstddef>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace bootlab_memory
{
  struct Descriptor
  {
    int fd;
    explicit Descriptor(int value) : fd(value) {}
    Descriptor(const Descriptor &) = delete;
    Descriptor &operator=(const Descriptor &) = delete;
    ~Descriptor()
    {
      if(fd != -1)
        ::close(fd);
    }
  };

  inline std::shared_ptr<void> open_panel(archive *reader,
                                          const std::string &name)
  {
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    if(name.size() >= sizeof(address.sun_path))
      throw std::runtime_error("Invalid BootLab panel name");
    std::memcpy(address.sun_path + 1, name.data(), name.size());
    const auto length = offsetof(sockaddr_un, sun_path) + 1 + name.size();
    Descriptor channel(::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0));
    const timeval timeout{30, 0};
    if(channel.fd == -1
       || setsockopt(channel.fd, SOL_SOCKET, SO_RCVTIMEO, &timeout,
                     sizeof(timeout)) != 0
       || connect(channel.fd, reinterpret_cast<sockaddr *>(&address),
                  length) != 0)
      throw std::runtime_error("BootLab memory panel is unavailable");
    ucred peer{};
    socklen_t size = sizeof(peer);
    if(getsockopt(channel.fd, SOL_SOCKET, SO_PEERCRED, &peer, &size) != 0
       || size != sizeof(peer) || peer.uid != geteuid())
      throw std::runtime_error("Unexpected BootLab panel owner");

    // One read-only descriptor. Memory mappings have independent positions
    // even when the same open file description goes to all MPI ranks.
    char tag = 0;
    iovec iov{&tag, 1};
    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
    msghdr message{};
    message.msg_iov = &iov;
    message.msg_iovlen = 1;
    message.msg_control = control;
    message.msg_controllen = sizeof(control);
    const auto bytes = recvmsg(channel.fd, &message, MSG_CMSG_CLOEXEC);
    auto *header = CMSG_FIRSTHDR(&message);
    if(bytes != 1 || !header || header->cmsg_level != SOL_SOCKET
       || header->cmsg_type != SCM_RIGHTS || header->cmsg_len != CMSG_LEN(sizeof(int)))
      throw std::runtime_error("Missing BootLab panel descriptor");
    Descriptor panel(-1);
    std::memcpy(&panel.fd, CMSG_DATA(header), sizeof(int));
    constexpr int required = F_SEAL_SEAL | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_WRITE;
    const int seals = fcntl(panel.fd, F_GET_SEALS);
    const int mode = fcntl(panel.fd, F_GETFL);
    struct stat status{};
    if(tag != '1' || (message.msg_flags & MSG_CTRUNC) || seals < 0
       || (seals & required) != required || mode < 0 || (mode & O_ACCMODE) != O_RDONLY
       || fstat(panel.fd, &status) != 0 || !S_ISREG(status.st_mode)
       || status.st_size < 1024 || status.st_size > 128 * 1024 * 1024)
      throw std::runtime_error("Invalid or writable BootLab memory panel");
    const auto n = static_cast<size_t>(status.st_size);
    auto *ptr = mmap(nullptr, n, PROT_READ, MAP_PRIVATE, panel.fd, 0);
    if(ptr == MAP_FAILED)
      throw std::runtime_error("Cannot map BootLab memory panel");
    std::shared_ptr<void> memory(ptr, [n](void *p) { munmap(p, n); });
    if(archive_read_support_format_tar(reader) != ARCHIVE_OK
       || archive_read_open_memory(reader, ptr, n) != ARCHIVE_OK)
      throw std::runtime_error("Invalid BootLab memory archive");
    return memory;
  }
}
#endif
